"""Trait conformance checking for `mo_v4.sema_traits`.

Ports upstream trait conformance resolution, inheritance, composition,
existentials (`Some[Trait]`), conditional conformances, `__extension` blocks,
negated traits (`not Deinitable [else "..."]`), associated types/aliases, and
the `AnyType` root, memoized via `mo_v4.query_db` when `ResolverContext` is
active and assumption-free.

# upstream: Mojo/lib/MojoParser/Traits.cpp
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp
"""

from std.collections import Dict, List, Optional
from std.hash import Hasher

from mo_v4.base import (
    AnalysisStatus,
    DeclId,
    FileId,
    INVALID_RAW_ID,
    IndeterminateReason,
    StringInterner,
    TypeId,
    fnv1a_64_str,
)
from mo_v4.core_ir import (
    CONF_CONDITIONAL,
    CONF_IMPLEMENTS,
    CONF_PARENT_TRAIT,
    CoreDeclKind,
    CoreTypeKind,
    CoreTypeStore,
    ParamExprStore,
)
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.query_db import (
    CacheStatus,
    Durability as QueryDurability,
    QUERY_KIND_INPUT,
    QUERY_KIND_USER_BASE,
    QueryKey,
    QueryPayload,
)
from mo_v4.sig import parse_where_constraint_text
from mo_v4.resolve import (
    ModuleScope,
    ResolverContext,
    ScopeKind,
    ResolvedSymbol,
    SYMBOL_ORIGIN_BASE,
    SYMBOL_ORIGIN_SOURCE,
    load_module_item_tree,
    module_scope,
    resolve_path,
)
from mo_v4.sema_infer import InferenceState, lookup_param
from mo_v4.syntax import (
    EnumDef,
    ExtensionDef,
    GreenArena,
    GreenHandle,
    ItemEntry,
    ItemKind,
    StructDef,
    SyntaxKind,
    TraitDef,
    UnionDef,
)


# Query kinds assigned above `QUERY_KIND_USER_BASE` (100).
# `resolve` uses +1..+3; `sig` uses +10; `sema_traits` uses +20..+21.
comptime QUERY_KIND_CONFORMS: UInt16 = QUERY_KIND_USER_BASE + UInt16(20)
comptime QUERY_KIND_IS_SUBTRAIT: UInt16 = QUERY_KIND_USER_BASE + UInt16(21)

# Reserved input key matching `mo_v4.resolve.resolver._BASE_IMAGE_INPUT_RAW_ID`.
comptime _BASE_IMAGE_INPUT_RAW_ID: UInt64 = UInt64(0xFFFF_FFFF_FFFF_0001)

# Tag bit separating `TypeId`-keyed conformance queries from `DeclId`-keyed ones.
comptime _KEY_TYPE_TAG: UInt64 = UInt64(1) << UInt64(63)
comptime _KEY_NAME_TAG: UInt64 = UInt64(1) << UInt64(62)

# Encoded `QueryPayload.tag` values for definitive memoized conformance results.
comptime _PAYLOAD_CONFORMS: UInt32 = UInt32(0)
comptime _PAYLOAD_DOES_NOT_CONFORM: UInt32 = UInt32(1)


# ===-----------------------------------------------------------------------===#
# ConformanceResult (TriBool + diagnostic reason & constraint notes)
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/Traits.cpp:doesNominalTypeConformToCached
@fieldwise_init
struct ConformanceStatus(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Three-state trait conformance verdict matching upstream `TriBool`."""

    var code: UInt8

    comptime CONFORMS = Self(0)
    comptime DOES_NOT_CONFORM = Self(1)
    comptime INDETERMINATE = Self(2)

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
            return "CONFORMS"
        if self.code == 1:
            return "DOES_NOT_CONFORM"
        if self.code == 2:
            return "INDETERMINATE"
        return "UNKNOWN"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# upstream: Mojo/lib/MojoParser/Constraints.cpp:attachConstraintNotes
struct ConformanceNote(Copyable, Movable):
    """Source-located conformance failure or unproven constraint note."""

    var message: String
    var file_id: FileId
    var start_byte: UInt32
    var end_byte: UInt32
    var prop_key: String
    var is_unproven: Bool

    def __init__(
        out self,
        message: String,
        file_id: FileId = FileId.INVALID,
        start_byte: UInt32 = UInt32(0),
        end_byte: UInt32 = UInt32(0),
        prop_key: String = "",
        is_unproven: Bool = False,
    ):
        self.message = message
        self.file_id = file_id
        self.start_byte = start_byte
        self.end_byte = end_byte
        self.prop_key = prop_key
        self.is_unproven = is_unproven

    def __init__(out self, *, copy: Self):
        self.message = copy.message
        self.file_id = copy.file_id
        self.start_byte = copy.start_byte
        self.end_byte = copy.end_byte
        self.prop_key = copy.prop_key
        self.is_unproven = copy.is_unproven


def _append_unique_conf_note(
    mut notes: List[ConformanceNote], note: ConformanceNote
):
    for i in range(len(notes)):
        if (
            notes[i].start_byte == note.start_byte
            and notes[i].prop_key == note.prop_key
            and notes[i].message == note.message
        ):
            return
    notes.append(note.copy())


# upstream: Mojo/lib/MojoParser/Traits.cpp:doesNominalTypeConformToWithDetails
struct ConformanceResult(Copyable, Movable, Writable):
    """Result of a trait conformance or `where` constraint check."""

    var status: ConformanceStatus
    var reason: String
    var indeterminate_reason: IndeterminateReason
    var notes: List[String]
    var located_notes: List[ConformanceNote]

    def __init__(
        out self,
        status: ConformanceStatus,
        reason: String = "",
        indeterminate_reason: IndeterminateReason = IndeterminateReason.NONE,
    ):
        self.status = status
        self.reason = reason
        self.indeterminate_reason = indeterminate_reason
        self.notes = List[String]()
        self.located_notes = List[ConformanceNote]()

    def __init__(out self, *, copy: Self):
        self.status = copy.status
        self.reason = copy.reason
        self.indeterminate_reason = copy.indeterminate_reason
        self.notes = copy.notes.copy()
        self.located_notes = copy.located_notes.copy()

    @staticmethod
    def conforms() -> Self:
        return Self(ConformanceStatus.CONFORMS)

    @staticmethod
    def does_not_conform(reason: String = "") -> Self:
        return Self(
            ConformanceStatus.DOES_NOT_CONFORM,
            reason,
            IndeterminateReason.NONE,
        )

    @staticmethod
    def does_not_conform_with_notes(
        reason: String, var notes: List[String]
    ) -> Self:
        var out = Self(
            ConformanceStatus.DOES_NOT_CONFORM,
            reason,
            IndeterminateReason.NONE,
        )
        out.notes = notes^
        return out^

    @staticmethod
    def indeterminate(
        reason: IndeterminateReason,
        detail: String = "",
    ) -> Self:
        var msg = detail
        if msg.byte_length() == 0:
            msg = String(reason.as_str())
        return Self(ConformanceStatus.INDETERMINATE, msg, reason)

    @staticmethod
    def indeterminate_with_notes(
        reason: IndeterminateReason,
        detail: String,
        var notes: List[String],
    ) -> Self:
        var out = Self.indeterminate(reason, detail)
        out.notes = notes^
        return out^

    @always_inline
    def is_conforms(self) -> Bool:
        return self.status == ConformanceStatus.CONFORMS

    @always_inline
    def is_does_not_conform(self) -> Bool:
        return self.status == ConformanceStatus.DOES_NOT_CONFORM

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.status == ConformanceStatus.INDETERMINATE

    @always_inline
    def is_definite(self) -> Bool:
        return self.status != ConformanceStatus.INDETERMINATE

    def to_analysis_status(self) -> AnalysisStatus:
        if self.is_conforms():
            return AnalysisStatus.KNOWN
        if self.is_does_not_conform():
            return AnalysisStatus.FAILED
        return AnalysisStatus.INDETERMINATE

    def with_note(self, note: String) -> Self:
        var out = self.copy()
        if note.byte_length() > 0:
            out.notes.append(note)
        return out^

    # upstream: Mojo/lib/MojoParser/Traits.cpp:doesNominalTypeConformToUncached (TriBool::operator&)
    def conjoin(self, other: Self) -> Self:
        """Logical conjunction: `NO` beats `INDETERMINATE` beats `CONFORMS`.

        Clears unproven notes when transitioning from `INDETERMINATE` to
        `DOES_NOT_CONFORM`, mirroring upstream `Traits.cpp:1157-1166`.
        """
        if self.is_does_not_conform():
            if other.is_does_not_conform():
                var merged = self.copy()
                if merged.reason.byte_length() == 0:
                    merged.reason = other.reason
                for i in range(len(other.notes)):
                    _append_unique(merged.notes, other.notes[i])
                for i in range(len(other.located_notes)):
                    if not other.located_notes[i].is_unproven:
                        _append_unique_conf_note(
                            merged.located_notes, other.located_notes[i]
                        )
                return merged^
            return self.copy()
        if other.is_does_not_conform():
            return other.copy()
        if self.is_indeterminate():
            if other.is_indeterminate():
                var merged = self.copy()
                for i in range(len(other.notes)):
                    _append_unique(merged.notes, other.notes[i])
                for i in range(len(other.located_notes)):
                    _append_unique_conf_note(
                        merged.located_notes, other.located_notes[i]
                    )
                return merged^
            return self.copy()
        return other.copy()

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.status.as_str())
        if self.is_does_not_conform() and self.reason.byte_length() > 0:
            writer.write("(", self.reason, ")")
        elif self.is_indeterminate():
            writer.write("(", self.indeterminate_reason.as_str())
            if self.reason.byte_length() > 0:
                writer.write(": ", self.reason)
            writer.write(")")


# ===-----------------------------------------------------------------------===#
# Parsed source/synthetic trait, conformance, and nominal decl records
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/Signatures.h:ParsedConstraint
struct ParsedConformanceEntry(Copyable, Movable):
    """Single declared, conditional, negated, or extension conformance entry."""

    var trait_name: String
    var trait_decl: DeclId
    var trait_type_id: TypeId
    var is_negated: Bool
    var is_extension: Bool
    var condition: String
    var else_message: String
    var has_else_message: Bool
    var clause_start: UInt32
    var clause_end: UInt32

    def __init__(
        out self,
        trait_name: String,
        trait_decl: DeclId = DeclId.INVALID,
        trait_type_id: TypeId = TypeId.INVALID,
        is_negated: Bool = False,
        is_extension: Bool = False,
        condition: String = "",
        else_message: String = "",
        has_else_message: Bool = False,
        clause_start: UInt32 = UInt32(0),
        clause_end: UInt32 = UInt32(0),
    ):
        self.trait_name = trait_name
        self.trait_decl = trait_decl
        self.trait_type_id = trait_type_id
        self.is_negated = is_negated
        self.is_extension = is_extension
        self.condition = condition
        self.else_message = else_message
        self.has_else_message = has_else_message or else_message.byte_length() > 0
        self.clause_start = clause_start
        self.clause_end = clause_end

    def __init__(out self, *, copy: Self):
        self.trait_name = copy.trait_name
        self.trait_decl = copy.trait_decl
        self.trait_type_id = copy.trait_type_id
        self.is_negated = copy.is_negated
        self.is_extension = copy.is_extension
        self.condition = copy.condition
        self.else_message = copy.else_message
        self.has_else_message = copy.has_else_message
        self.clause_start = copy.clause_start
        self.clause_end = copy.clause_end


struct ParsedNominalInfo(Copyable, Movable):
    """Parsed conformance metadata for a struct, enum, union, trait, or extension."""

    var name: String
    var decl_id: DeclId
    var file_id: FileId
    var kind: CoreDeclKind
    var param_names: List[String]
    var conformances: List[ParsedConformanceEntry]
    var negated_traits: List[ParsedConformanceEntry]
    var methods: List[String]
    var aliases: List[String]
    var default_aliases: List[String]
    var alias_values: Dict[String, String]
    var is_register_passable: Bool
    var is_trivial_register_passable: Bool
    var is_explicit_destroy: Bool
    var explicit_destroy_reason: String
    var has_explicit_destroy_reason: Bool
    var header_where_clauses: List[String]
    var header_where_messages: List[String]

    def __init__(
        out self,
        name: String,
        kind: CoreDeclKind = CoreDeclKind.STRUCT,
        decl_id: DeclId = DeclId.INVALID,
        file_id: FileId = FileId.INVALID,
    ):
        self.name = name
        self.decl_id = decl_id
        self.file_id = file_id
        self.kind = kind
        self.param_names = List[String]()
        self.conformances = List[ParsedConformanceEntry]()
        self.negated_traits = List[ParsedConformanceEntry]()
        self.methods = List[String]()
        self.aliases = List[String]()
        self.default_aliases = List[String]()
        self.alias_values = Dict[String, String]()
        self.is_register_passable = False
        self.is_trivial_register_passable = False
        self.is_explicit_destroy = False
        self.explicit_destroy_reason = String("")
        self.has_explicit_destroy_reason = False
        self.header_where_clauses = List[String]()
        self.header_where_messages = List[String]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.decl_id = copy.decl_id
        self.file_id = copy.file_id
        self.kind = copy.kind
        self.param_names = copy.param_names.copy()
        self.conformances = copy.conformances.copy()
        self.negated_traits = copy.negated_traits.copy()
        self.methods = copy.methods.copy()
        self.aliases = copy.aliases.copy()
        self.default_aliases = copy.default_aliases.copy()
        self.alias_values = copy.alias_values.copy()
        self.is_register_passable = copy.is_register_passable
        self.is_trivial_register_passable = copy.is_trivial_register_passable
        self.is_explicit_destroy = copy.is_explicit_destroy
        self.explicit_destroy_reason = copy.explicit_destroy_reason
        self.has_explicit_destroy_reason = copy.has_explicit_destroy_reason
        self.header_where_clauses = copy.header_where_clauses.copy()
        self.header_where_messages = copy.header_where_messages.copy()

    def find_negated(self, trait_name: String) -> Optional[ParsedConformanceEntry]:
        var target = _base_trait_leaf(trait_name)
        for i in range(len(self.negated_traits)):
            if _base_trait_leaf(self.negated_traits[i].trait_name) == target:
                return Optional(self.negated_traits[i].copy())
        return None

    def has_method(self, name: String) -> Bool:
        for i in range(len(self.methods)):
            if self.methods[i] == name:
                return True
        return False

    def has_alias(self, name: String) -> Bool:
        for i in range(len(self.aliases)):
            if self.aliases[i] == name:
                return True
        return False

    def has_default_alias(self, name: String) -> Bool:
        for i in range(len(self.default_aliases)):
            if self.default_aliases[i] == name:
                return True
        return False


# ===-----------------------------------------------------------------------===#
# String / syntax parsing helpers
# ===-----------------------------------------------------------------------===#


def _is_ws(b: UInt8) -> Bool:
    return (
        b == UInt8(ord(" "))
        or b == UInt8(ord("\t"))
        or b == UInt8(ord("\r"))
        or b == UInt8(ord("\n"))
    )


def _is_ident_char(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("_"))
    )


def _trim(s: StringSpan[_]) -> String:
    var b = s.as_bytes()
    var lo = 0
    var hi = len(b)
    while lo < hi and _is_ws(b[lo]):
        lo += 1
    while hi > lo and _is_ws(b[hi - 1]):
        hi -= 1
    var out = String("")
    if lo < hi:
        out.write(StringSpan(unsafe_from_utf8=b[lo:hi]))
    return out^


def _starts_with(s: StringSpan[_], pfx: StaticString) -> Bool:
    var sb = s.as_bytes()
    var pb = pfx.as_bytes()
    if len(sb) < len(pb):
        return False
    for i in range(len(pb)):
        if sb[i] != pb[i]:
            return False
    return True


def _ends_with(s: StringSpan[_], sfx: StaticString) -> Bool:
    var sb = s.as_bytes()
    var nb = sfx.as_bytes()
    if len(sb) < len(nb):
        return False
    var off = len(sb) - len(nb)
    for i in range(len(nb)):
        if sb[off + i] != nb[i]:
            return False
    return True


def _contains(s: StringSpan[_], needle: StaticString) -> Bool:
    var sb = s.as_bytes()
    var nb = needle.as_bytes()
    if len(nb) == 0:
        return True
    if len(sb) < len(nb):
        return False
    for i in range(len(sb) - len(nb) + 1):
        var ok = True
        for j in range(len(nb)):
            if sb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def _append_unique(mut items: List[String], value: String):
    for i in range(len(items)):
        if items[i] == value:
            return
    items.append(value)


def _str_in_list(items: List[String], value: String) -> Bool:
    for i in range(len(items)):
        if items[i] == value:
            return True
    return False


def _strip_outer_parens(raw: String) -> String:
    var s = _trim(raw)
    while s.byte_length() >= 2:
        var b = s.as_bytes()
        if b[0] != UInt8(ord("(")) or b[len(b) - 1] != UInt8(ord(")")):
            break
        var depth = 0
        var in_q: UInt8 = 0
        var wraps_all = True
        for i in range(len(b)):
            var ch = b[i]
            if in_q != 0:
                if ch == UInt8(ord("\\")) and i + 1 < len(b):
                    continue
                if ch == in_q:
                    in_q = 0
                continue
            if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
                in_q = ch
            elif ch == UInt8(ord("(")) or ch == UInt8(ord("[")) or ch == UInt8(ord("{")):
                depth += 1
            elif ch == UInt8(ord(")")) or ch == UInt8(ord("]")) or ch == UInt8(ord("}")):
                depth -= 1
                if depth == 0 and i + 1 < len(b):
                    wraps_all = False
                    break
        if not wraps_all:
            break
        var _t1 = _trim(StringSpan(unsafe_from_utf8=b[1 : len(b) - 1]))
        s = _t1^
    return s^


def _split_top_level_char(raw: String, sep: UInt8) -> List[String]:
    """Split `raw` on `sep` outside brackets and quotes."""
    var out = List[String]()
    var b = raw.as_bytes()
    var n = len(b)
    var depth = 0
    var in_q: UInt8 = 0
    var escaped = False
    var start = 0
    for i in range(n):
        var ch = b[i]
        if in_q != 0:
            if escaped:
                escaped = False
            elif ch == UInt8(ord("\\")):
                escaped = True
            elif ch == in_q:
                in_q = 0
            continue
        if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
            in_q = ch
            continue
        if ch == UInt8(ord("(")) or ch == UInt8(ord("[")) or ch == UInt8(ord("{")):
            depth += 1
        elif ch == UInt8(ord(")")) or ch == UInt8(ord("]")) or ch == UInt8(ord("}")):
            if depth > 0:
                depth -= 1
        elif ch == sep and depth == 0:
            var part = _trim(StringSpan(unsafe_from_utf8=b[start:i]))
            if part.byte_length() > 0:
                out.append(part^)
            start = i + 1
    if start < n:
        var tail = _trim(StringSpan(unsafe_from_utf8=b[start:n]))
        if tail.byte_length() > 0:
            out.append(tail^)
    return out^


def _find_top_level_keyword(raw: String, kw: StaticString) -> Int:
    """Find `kw` as a standalone word at bracket/quote depth 0."""
    var b = raw.as_bytes()
    var kb = kw.as_bytes()
    var n = len(b)
    var kn = len(kb)
    if kn == 0 or n < kn:
        return -1
    var depth = 0
    var in_q: UInt8 = 0
    var escaped = False
    for i in range(n):
        var ch = b[i]
        if in_q != 0:
            if escaped:
                escaped = False
            elif ch == UInt8(ord("\\")):
                escaped = True
            elif ch == in_q:
                in_q = 0
            continue
        if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
            in_q = ch
            continue
        if ch == UInt8(ord("(")) or ch == UInt8(ord("[")) or ch == UInt8(ord("{")):
            depth += 1
            continue
        if ch == UInt8(ord(")")) or ch == UInt8(ord("]")) or ch == UInt8(ord("}")):
            if depth > 0:
                depth -= 1
            continue
        if depth == 0 and i + kn <= n:
            var ok_left = i == 0 or not _is_ident_char(b[i - 1])
            var ok_right = i + kn == n or not _is_ident_char(b[i + kn])
            if ok_left and ok_right:
                var matched = True
                for j in range(kn):
                    if b[i + j] != kb[j]:
                        matched = False
                        break
                if matched:
                    return i
    return -1


def _find_top_level_char(raw: String, target: UInt8) -> Int:
    var b = raw.as_bytes()
    var depth = 0
    var in_q: UInt8 = 0
    var escaped = False
    var is_opener = (
        target == UInt8(ord("("))
        or target == UInt8(ord("["))
        or target == UInt8(ord("{"))
    )
    var is_closer = (
        target == UInt8(ord(")"))
        or target == UInt8(ord("]"))
        or target == UInt8(ord("}"))
    )
    for i in range(len(b)):
        var ch = b[i]
        if in_q != 0:
            if escaped:
                escaped = False
            elif ch == UInt8(ord("\\")):
                escaped = True
            elif ch == in_q:
                in_q = 0
            continue
        if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
            in_q = ch
        elif ch == UInt8(ord("(")) or ch == UInt8(ord("[")) or ch == UInt8(ord("{")):
            if is_opener and ch == target and depth == 0:
                return i
            depth += 1
        elif ch == UInt8(ord(")")) or ch == UInt8(ord("]")) or ch == UInt8(ord("}")):
            if depth > 0:
                if is_closer and ch == target and depth == 1:
                    return i
                depth -= 1
            elif is_closer and ch == target:
                return i
        elif ch == target and depth == 0:
            return i
    return -1


def _unquote_string_literal(raw: String) -> String:
    """Unquote single, adjacent, or parenthesized multi-line string literals.

    # upstream: Mojo/lib/MojoParser/Signatures.cpp:1499-1530
    """
    var s = _strip_outer_parens(raw)
    var b = s.as_bytes()
    var n = len(b)
    if n < 2:
        return s^
    var pos = 0
    while pos < n and (
        b[pos] == UInt8(ord(" "))
        or b[pos] == UInt8(ord("\t"))
        or b[pos] == UInt8(ord("\n"))
        or b[pos] == UInt8(ord("\r"))
    ):
        pos += 1
    if pos >= n or (b[pos] != UInt8(ord('"')) and b[pos] != UInt8(ord("'"))):
        return s^
    var out = String("")
    var seg_count = 0
    while pos < n:
        var q = b[pos]
        if q != UInt8(ord('"')) and q != UInt8(ord("'")):
            return s^
        var i = pos + 1
        var closed = False
        while i < n:
            if b[i] == UInt8(ord("\\")) and i + 1 < n:
                var nxt = b[i + 1]
                if nxt == UInt8(ord("n")):
                    out.write("\n")
                elif nxt == UInt8(ord("t")):
                    out.write("\t")
                elif nxt == UInt8(ord("r")):
                    out.write("\r")
                else:
                    out.write(StringSpan(unsafe_from_utf8=b[i + 1 : i + 2]))
                i += 2
            elif b[i] == q:
                closed = True
                i += 1
                break
            else:
                out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
                i += 1
        if not closed:
            return s^
        seg_count += 1
        pos = i
        while pos < n and (
            b[pos] == UInt8(ord(" "))
            or b[pos] == UInt8(ord("\t"))
            or b[pos] == UInt8(ord("\n"))
            or b[pos] == UInt8(ord("\r"))
        ):
            pos += 1
    if seg_count == 0:
        return s^
    return out^


def _split_top_level_and(raw: String) -> List[String]:
    var out = List[String]()
    var cur = _trim(raw)
    while cur.byte_length() > 0:
        var ap = _find_top_level_keyword(cur, "and")
        if ap < 0:
            out.append(cur^)
            break
        var cb = cur.as_bytes()
        var lhs = _trim(StringSpan(unsafe_from_utf8=cb[:ap]))
        if lhs.byte_length() > 0:
            out.append(lhs^)
        var _rest = _trim(StringSpan(unsafe_from_utf8=cb[ap + 3 :]))
        cur = _rest^
    return out^


def _is_quoted_string_expr(raw: String) -> Bool:
    var s = _strip_outer_parens(raw)
    var b = s.as_bytes()
    var n = len(b)
    if n < 2:
        return False
    var pos = 0
    while pos < n and (
        b[pos] == UInt8(ord(" "))
        or b[pos] == UInt8(ord("\t"))
        or b[pos] == UInt8(ord("\n"))
        or b[pos] == UInt8(ord("\r"))
    ):
        pos += 1
    if pos >= n or (b[pos] != UInt8(ord('"')) and b[pos] != UInt8(ord("'"))):
        return False
    while pos < n:
        var q = b[pos]
        if q != UInt8(ord('"')) and q != UInt8(ord("'")):
            return False
        var i = pos + 1
        var closed = False
        while i < n:
            if b[i] == UInt8(ord("\\")) and i + 1 < n:
                i += 2
            elif b[i] == q:
                closed = True
                i += 1
                break
            else:
                i += 1
        if not closed:
            return False
        pos = i
        while pos < n and (
            b[pos] == UInt8(ord(" "))
            or b[pos] == UInt8(ord("\t"))
            or b[pos] == UInt8(ord("\n"))
            or b[pos] == UInt8(ord("\r"))
        ):
            pos += 1
    return True


def _split_generic_head_args(raw: String) -> Tuple[String, List[String]]:
    """Split `Foo[A, B]` into `("Foo", ["A", "B"])`."""
    var s = _strip_outer_parens(raw)
    var lb = _find_top_level_char(s, UInt8(ord("[")))
    if lb < 0:
        return (s^, List[String]())
    var b = s.as_bytes()
    var head = _trim(StringSpan(unsafe_from_utf8=b[:lb]))
    var depth = 0
    var rb = -1
    var in_q: UInt8 = 0
    var escaped = False
    for i in range(lb, len(b)):
        var ch = b[i]
        if in_q != 0:
            if escaped:
                escaped = False
            elif ch == UInt8(ord("\\")):
                escaped = True
            elif ch == in_q:
                in_q = 0
            continue
        if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
            in_q = ch
        elif ch == UInt8(ord("[")):
            depth += 1
        elif ch == UInt8(ord("]")):
            depth -= 1
            if depth == 0:
                rb = i
                break
    if rb <= lb:
        return (head^, List[String]())
    var inner = _trim(StringSpan(unsafe_from_utf8=b[lb + 1 : rb]))
    return (head^, _split_top_level_char(inner, UInt8(ord(","))))


def _is_existential_some(raw: String) -> Bool:
    var parts = _split_generic_head_args(raw)
    return parts[0] == "Some" and len(parts[1]) >= 1


def _unwrap_existential_some(raw: String) -> String:
    var s = _strip_outer_parens(raw)
    var lb = _find_top_level_char(s, UInt8(ord("[")))
    if lb < 0:
        return s^
    var b = s.as_bytes()
    var head = _trim(StringSpan(unsafe_from_utf8=b[:lb]))
    if head != "Some":
        return s^
    var depth = 0
    var rb = -1
    for i in range(lb, len(b)):
        var ch = b[i]
        if ch == UInt8(ord("[")):
            depth += 1
        elif ch == UInt8(ord("]")):
            depth -= 1
            if depth == 0:
                rb = i
                break
    if rb <= lb:
        return s^
    return _trim(StringSpan(unsafe_from_utf8=b[lb + 1 : rb]))


def _split_trait_composition(raw: String) -> List[String]:
    """Split `A & B & C` into `["A", "B", "C"]` at top-level `&`."""
    var s = _strip_outer_parens(raw)
    if s.byte_length() == 0:
        return List[String]()
    return _split_top_level_char(s, UInt8(ord("&")))


def _base_trait_leaf(raw: String) -> String:
    var s = _strip_outer_parens(raw)
    var parts = _split_generic_head_args(s)
    var head = parts[0]
    var b = head.as_bytes()
    var last_dot = -1
    for i in range(len(b)):
        if b[i] == UInt8(ord(".")):
            last_dot = i
    if last_dot >= 0 and last_dot + 1 < len(b):
        return String(StringSpan(unsafe_from_utf8=b[last_dot + 1 :]))
    return head^


def _is_any_type_name(raw: String) -> Bool:
    var leaf = _base_trait_leaf(raw)
    return leaf == "AnyType"


def _render_handle_text(arena: GreenArena, h: GreenHandle, mut out: String):
    if h.is_token():
        var k = arena.child_kind(h)
        if k == SyntaxKind.TOK_SKIPPED_BODY or k == SyntaxKind.TOK_EOF:
            return
        out.write(arena.token_text(h))
        return
    var n = arena.node_child_count(h)
    for i in range(n):
        _render_handle_text(arena, arena.node_child_at(h, i), out)


def _node_text(arena: GreenArena, h: GreenHandle) -> String:
    var out = String("")
    if h.is_valid():
        _render_handle_text(arena, h, out)
    return out^


def _find_child(
    arena: GreenArena, node: GreenHandle, target: SyntaxKind
) -> GreenHandle:
    if not node.is_node():
        return GreenHandle.INVALID
    var n = arena.node_child_count(node)
    for i in range(n):
        var ch = arena.node_child_at(node, i)
        if arena.child_kind(ch) == target:
            return ch
    return GreenHandle.INVALID


def _strip_leading_comments_with_offset(raw: String) -> Tuple[String, Int]:
    """Skip leading whitespace and `# ...` comment lines, returning `(rest, byte_offset)`."""
    var b = raw.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        if _is_ws(b[i]):
            i += 1
            continue
        if b[i] == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        break
    var hi = n
    while hi > i and _is_ws(b[hi - 1]):
        hi -= 1
    if i >= hi:
        return (String(""), i)
    return (String(StringSpan(unsafe_from_utf8=b[i:hi])), i)


def _split_top_level_commas_with_spans(
    raw: String,
) -> List[Tuple[String, Int, Int]]:
    """Split `raw` on top-level commas, preserving trimmed byte ranges (skipping `#` comments)."""
    var out = List[Tuple[String, Int, Int]]()
    var b = raw.as_bytes()
    var n = len(b)
    var depth_paren = 0
    var depth_brack = 0
    var depth_brace = 0
    var in_q: UInt8 = 0
    var escaped = False
    var start = 0
    var i = 0
    while i < n:
        var ch = b[i]
        if in_q != 0:
            if escaped:
                escaped = False
            elif ch == UInt8(ord("\\")):
                escaped = True
            elif ch == in_q:
                in_q = 0
            i += 1
            continue
        if ch == UInt8(ord("#")):
            while i < n and b[i] != UInt8(ord("\n")):
                i += 1
            continue
        if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
            in_q = ch
        elif ch == UInt8(ord("(")):
            depth_paren += 1
        elif ch == UInt8(ord(")")) and depth_paren > 0:
            depth_paren -= 1
        elif ch == UInt8(ord("[")):
            depth_brack += 1
        elif ch == UInt8(ord("]")) and depth_brack > 0:
            depth_brack -= 1
        elif ch == UInt8(ord("{")):
            depth_brace += 1
        elif ch == UInt8(ord("}")) and depth_brace > 0:
            depth_brace -= 1
        elif (
            ch == UInt8(ord(","))
            and depth_paren == 0
            and depth_brack == 0
            and depth_brace == 0
        ):
            var seg = String(StringSpan(unsafe_from_utf8=b[start:i]))
            var stripped = _strip_leading_comments_with_offset(seg)
            if stripped[0].byte_length() > 0:
                var lo = start + stripped[1]
                var hi = lo + stripped[0].byte_length()
                out.append((stripped[0], lo, hi))
            start = i + 1
        i += 1
    var tail_seg = String(StringSpan(unsafe_from_utf8=b[start:n]))
    var stripped_tail = _strip_leading_comments_with_offset(tail_seg)
    if stripped_tail[0].byte_length() > 0:
        var lo = start + stripped_tail[1]
        var hi = lo + stripped_tail[0].byte_length()
        out.append((stripped_tail[0], lo, hi))
    return out^


def _find_child_rel_offset(
    arena: GreenArena, parent: GreenHandle, target: GreenHandle
) -> Int:
    if not parent.is_node():
        return -1
    var off = 0
    var n = arena.node_child_count(parent)
    for i in range(n):
        var ch = arena.node_child_at(parent, i)
        if ch.raw == target.raw:
            return off
        off += Int(arena.child_text_len(ch))
    return -1


def _find_item_abs_offset(
    arena: GreenArena, root: GreenHandle, target: GreenHandle
) -> UInt32:
    if not root.is_node():
        return UInt32(0)
    var off = UInt32(0)
    var n = arena.node_child_count(root)
    for i in range(n):
        var ch = arena.node_child_at(root, i)
        if ch.raw == target.raw:
            return off
        off += arena.child_text_len(ch)
    return UInt32(0)


def _strip_outer_parens_with_offset(raw: String) -> Tuple[String, Int]:
    var b = raw.as_bytes()
    var lo = 0
    var hi = len(b)
    while lo < hi and _is_ws(b[lo]):
        lo += 1
    while hi > lo and _is_ws(b[hi - 1]):
        hi -= 1
    if hi - lo >= 2 and b[lo] == UInt8(ord("(")) and b[hi - 1] == UInt8(ord(")")):
        # Verify the leading `(` matches the trailing `)`.
        var depth = 0
        var matches_end = True
        var in_q: UInt8 = 0
        var esc = False
        for k in range(lo, hi):
            var c = b[k]
            if in_q != 0:
                if esc:
                    esc = False
                elif c == UInt8(ord("\\")):
                    esc = True
                elif c == in_q:
                    in_q = 0
                continue
            if c == UInt8(ord('"')) or c == UInt8(ord("'")):
                in_q = c
            elif c == UInt8(ord("(")):
                depth += 1
            elif c == UInt8(ord(")")):
                depth -= 1
                if depth == 0 and k < hi - 1:
                    matches_end = False
                    break
        if matches_end:
            return (String(StringSpan(unsafe_from_utf8=b[lo + 1 : hi - 1])), lo + 1)
    return (String(StringSpan(unsafe_from_utf8=b[lo:hi])), lo)


def _parse_single_conformance_entry(
    raw_entry: String,
    is_extension: Bool = False,
    clause_start: UInt32 = UInt32(0),
    clause_end: UInt32 = UInt32(0),
) -> List[ParsedConformanceEntry]:
    """Parse one conformance list entry, handling `not`, `where`, `else`, and `&`."""
    var out = List[ParsedConformanceEntry]()
    var s = _trim(raw_entry)
    if s.byte_length() == 0:
        return out^

    # Extract trailing `where <cond>` (supporting both `(cond, "msg")` and `else "msg"`).
    var cond = String("")
    var else_msg = String("")
    var has_else_msg = False
    var where_pos = _find_top_level_keyword(s, "where")
    if where_pos >= 0:
        var sb = s.as_bytes()
        var raw_where = _trim(StringSpan(unsafe_from_utf8=sb[where_pos + 5 :]))
        var pw = parse_where_constraint_text(raw_where)
        cond = _trim(pw.cond_text)
        if pw.has_message:
            else_msg = pw.message
            has_else_msg = True
        var _t3 = _trim(StringSpan(unsafe_from_utf8=sb[:where_pos]))
        s = _t3^
    else:
        # Extract trailing `else "..."` / `else ("..."\n"...")` message on `not Trait else "..."`.
        var else_pos = _find_top_level_keyword(s, "else")
        if else_pos >= 0:
            var sb = s.as_bytes()
            var msg_raw = _trim(StringSpan(unsafe_from_utf8=sb[else_pos + 4 :]))
            else_msg = _unquote_string_literal(msg_raw)
            has_else_msg = True
            var _t2 = _trim(StringSpan(unsafe_from_utf8=sb[:else_pos]))
            s = _t2^

    # Detect leading `not <Trait>`.
    var is_neg = False
    if _starts_with(s, "not ") or _starts_with(s, "not\t"):
        is_neg = True
        var sb = s.as_bytes()
        var _t4 = _trim(StringSpan(unsafe_from_utf8=sb[3:]))
        s = _t4^

    # Split trait composition `A & B` if present.
    var parts = _split_trait_composition(s)
    for i in range(len(parts)):
        var p = _trim(parts[i])
        if p.byte_length() == 0:
            continue
        out.append(
            ParsedConformanceEntry(
                trait_name=p,
                is_negated=is_neg,
                is_extension=is_extension,
                condition=cond,
                else_message=else_msg,
                has_else_message=has_else_msg,
                clause_start=clause_start,
                clause_end=clause_end,
            )
        )
    return out^


def _apply_conformance_list_text(
    raw_list: String,
    mut info: ParsedNominalInfo,
    is_extension: Bool = False,
    list_base_offset: UInt32 = UInt32(0),
):
    var inner_pair = _strip_outer_parens_with_offset(raw_list)
    var s = inner_pair[0]
    var base_off = list_base_offset + UInt32(inner_pair[1])
    if s.byte_length() == 0:
        return
    var entries = _split_top_level_commas_with_spans(s)
    for i in range(len(entries)):
        var c_s = base_off + UInt32(entries[i][1])
        var c_e = base_off + UInt32(entries[i][2])
        var parsed = _parse_single_conformance_entry(
            entries[i][0], is_extension, c_s, c_e
        )
        for j in range(len(parsed)):
            var ent = parsed[j].copy()
            if ent.is_negated:
                info.negated_traits.append(ent^)
            else:
                info.conformances.append(ent^)


def _apply_param_names_from_bracket_list(raw_list: String, mut info: ParsedNominalInfo):
    var s = _trim(raw_list)
    var b = s.as_bytes()
    if len(b) >= 2 and b[0] == UInt8(ord("[")) and b[len(b) - 1] == UInt8(ord("]")):
        var _t5 = _trim(StringSpan(unsafe_from_utf8=b[1 : len(b) - 1]))
        s = _t5^
    var entries = _split_top_level_char(s, UInt8(ord(",")))
    for i in range(len(entries)):
        var ent = _trim(entries[i])
        if ent.byte_length() == 0 or ent == "/" or ent == "*":
            continue
        var cp = _find_top_level_char(ent, UInt8(ord(":")))
        var nm = ent
        if cp >= 0:
            var _t6 = _trim(StringSpan(unsafe_from_utf8=ent.as_bytes()[:cp]))
            nm = _t6^
        else:
            var eqp = _find_top_level_char(ent, UInt8(ord("=")))
            if eqp >= 0:
                var _t7 = _trim(StringSpan(unsafe_from_utf8=ent.as_bytes()[:eqp]))
                nm = _t7^
        if _starts_with(nm, "mut "):
            var _t8 = _trim(StringSpan(unsafe_from_utf8=nm.as_bytes()[4:]))
            nm = _t8^
        elif _starts_with(nm, "var "):
            var _t9 = _trim(StringSpan(unsafe_from_utf8=nm.as_bytes()[4:]))
            nm = _t9^
        if _starts_with(nm, "*"):
            var _t10 = _trim(StringSpan(unsafe_from_utf8=nm.as_bytes()[1:]))
            nm = _t10^
        if nm.byte_length() > 0:
            info.param_names.append(nm^)


def _apply_decorators(
    arena: GreenArena, decorators: List[GreenHandle], mut info: ParsedNominalInfo
):
    for i in range(len(decorators)):
        var raw = _trim(_node_text(arena, decorators[i]))
        if _starts_with(raw, "@register_passable"):
            info.is_register_passable = True
            if _contains(raw, "trivial"):
                info.is_trivial_register_passable = True
        elif _starts_with(raw, "@explicit_destroy"):
            var rb = raw.as_bytes()
            var is_exact = len(rb) == 17 or not _is_ident_char(rb[17])
            if not is_exact:
                continue
            info.is_explicit_destroy = True
            var lp = _find_top_level_char(raw, UInt8(ord("(")))
            var rp = _find_top_level_char(raw, UInt8(ord(")")))
            if lp >= 0 and rp > lp:
                var arg = _trim(
                    StringSpan(unsafe_from_utf8=raw.as_bytes()[lp + 1 : rp])
                )
                if _is_quoted_string_expr(arg):
                    info.explicit_destroy_reason = _unquote_string_literal(arg)
                    info.has_explicit_destroy_reason = True


def _extract_alias_binding(
    arena: GreenArena, node: GreenHandle, mut info: ParsedNominalInfo
):
    var hdr = _find_child(arena, node, SyntaxKind.HEADER)
    if not hdr.is_valid():
        return
    var raw = _trim(_node_text(arena, hdr))
    if _starts_with(raw, "alias "):
        var _t11 = _trim(StringSpan(unsafe_from_utf8=raw.as_bytes()[6:]))
        raw = _t11^
    elif _starts_with(raw, "comptime "):
        var _t12 = _trim(StringSpan(unsafe_from_utf8=raw.as_bytes()[9:]))
        raw = _t12^
    var eq_pos = _find_top_level_char(raw, UInt8(ord("=")))
    var lhs = raw
    var val = String("")
    if eq_pos >= 0:
        lhs = _trim(StringSpan(unsafe_from_utf8=raw.as_bytes()[:eq_pos]))
        val = _trim(StringSpan(unsafe_from_utf8=raw.as_bytes()[eq_pos + 1 :]))
    var cp = _find_top_level_char(lhs, UInt8(ord(":")))
    var name = lhs
    if cp >= 0:
        name = _trim(StringSpan(unsafe_from_utf8=lhs.as_bytes()[:cp]))
    var generic = _split_generic_head_args(name)
    name = _trim(generic[0])
    if name.byte_length() == 0:
        return
    _append_unique(info.aliases, name)
    if eq_pos >= 0:
        _append_unique(info.default_aliases, name)
        info.alias_values[name] = val


def _extract_body_members(
    arena: GreenArena, decl_handle: GreenHandle, mut info: ParsedNominalInfo
):
    var blk = _find_child(arena, decl_handle, SyntaxKind.BLOCK)
    if not blk.is_valid():
        return
    var n = arena.node_child_count(blk)
    for i in range(n):
        var ch = arena.node_child_at(blk, i)
        var k = arena.child_kind(ch)
        if k == SyntaxKind.DECL_FUNC:
            var hdr = _find_child(arena, ch, SyntaxKind.HEADER)
            if hdr.is_valid():
                var raw = _trim(_node_text(arena, hdr))
                var nm = _extract_fn_name_from_header(raw)
                if nm.byte_length() > 0:
                    _append_unique(info.methods, nm)
        elif k == SyntaxKind.DECL_ALIAS or k == SyntaxKind.DECL_COMPTIME:
            _extract_alias_binding(arena, ch, info)


def _extract_fn_name_from_header(raw: String) -> String:
    var s = _trim(raw)
    if _starts_with(s, "async "):
        var _t13 = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[6:]))
        s = _t13^
    if _starts_with(s, "def "):
        var _t14 = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[4:]))
        s = _t14^
    elif _starts_with(s, "fn "):
        var _t15 = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[3:]))
        s = _t15^
    var b = s.as_bytes()
    var end = 0
    while end < len(b) and _is_ident_char(b[end]):
        end += 1
    if end == 0:
        return String("")
    return String(StringSpan(unsafe_from_utf8=b[:end]))


def _extract_header_where(raw_hdr: String, mut info: ParsedNominalInfo):
    var s = _trim(raw_hdr)
    if _ends_with(s, ":"):
        var _t16 = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[: len(s.as_bytes()) - 1]))
        s = _t16^
    var wpos = _find_top_level_keyword(s, "where")
    if wpos < 0:
        return
    var raw_tail = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[wpos + 5 :]))
    var pw = parse_where_constraint_text(raw_tail)
    var tail = _trim(pw.cond_text)
    var msg = pw.message
    if tail.byte_length() > 0:
        info.header_where_clauses.append(tail^)
        info.header_where_messages.append(msg^)


def _parse_extension_header_target(
    raw_hdr: String, mut info: ParsedNominalInfo
) -> String:
    """Parse `__extension[T: ...] Target[T](Trait where ...) where ...:`."""
    var s = _trim(raw_hdr)
    if _ends_with(s, ":"):
        var _t18 = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[: len(s.as_bytes()) - 1]))
        s = _t18^
    if _starts_with(s, "__extension"):
        var _t19 = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[11:]))
        s = _t19^
    elif _starts_with(s, "extension"):
        var _t20 = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[9:]))
        s = _t20^

    # Optional leading extension type params `[T: Writable]`.
    if _starts_with(s, "["):
        var b = s.as_bytes()
        var depth = 0
        var rb = -1
        for i in range(len(b)):
            if b[i] == UInt8(ord("[")):
                depth += 1
            elif b[i] == UInt8(ord("]")):
                depth -= 1
                if depth == 0:
                    rb = i
                    break
        if rb > 0:
            _apply_param_names_from_bracket_list(
                String(StringSpan(unsafe_from_utf8=b[: rb + 1])), info
            )
            var _t21 = _trim(StringSpan(unsafe_from_utf8=b[rb + 1 :]))
            s = _t21^

    # Extract trailing `where` clause (on extension itself).
    var wpos = _find_top_level_keyword(s, "where")
    var ext_where = String("")
    var ext_msg = String("")
    if wpos >= 0:
        var _t22 = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[wpos + 5 :]))
        ext_where = _t22^
        var epos = _find_top_level_keyword(ext_where, "else")
        if epos >= 0:
            ext_msg = _unquote_string_literal(
                String(StringSpan(unsafe_from_utf8=ext_where.as_bytes()[epos + 4 :]))
            )
            var _t23 = _trim(StringSpan(unsafe_from_utf8=ext_where.as_bytes()[:epos]))
            ext_where = _t23^
        var _t24 = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[:wpos]))
        s = _t24^

    # Target name (optionally with `[...]`) followed by optional `(Trait1, Trait2)`.
    var lp = _find_top_level_char(s, UInt8(ord("(")))
    var target_raw = s
    if lp >= 0:
        target_raw = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[:lp]))
        var conf_raw = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[lp:]))
        _apply_conformance_list_text(conf_raw, info, is_extension=True)
        if ext_where.byte_length() > 0:
            for ci in range(len(info.conformances)):
                if info.conformances[ci].condition.byte_length() == 0:
                    info.conformances[ci].condition = ext_where
                    if info.conformances[ci].else_message.byte_length() == 0:
                        info.conformances[ci].else_message = ext_msg
    if ext_where.byte_length() > 0:
        info.header_where_clauses.append(ext_where^)
        info.header_where_messages.append(ext_msg^)
    var parts = _split_generic_head_args(target_raw)
    if len(info.param_names) == 0:
        for pi in range(len(parts[1])):
            info.param_names.append(parts[1][pi])
    return _trim(parts[0])


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:resolveSignature
def parse_nominal_info_from_cst(
    arena: GreenArena,
    item: ItemEntry,
    name: String,
    decl_id: DeclId = DeclId.INVALID,
    file_id: FileId = FileId.INVALID,
    decl_abs_off: UInt32 = UInt32(0),
) -> ParsedNominalInfo:
    """Extract conformances, negated traits, decorators, and associated aliases from CST."""
    var kind = CoreDeclKind.STRUCT
    if item.kind == ItemKind.TRAIT:
        kind = CoreDeclKind.TRAIT
    elif item.kind == ItemKind.ENUM:
        kind = CoreDeclKind.ENUM
    elif item.kind == ItemKind.UNION:
        kind = CoreDeclKind.UNION
    elif item.kind == ItemKind.EXTENSION:
        kind = CoreDeclKind.EXTENSION

    var info = ParsedNominalInfo(name, kind, decl_id, file_id)
    var hdr = _find_child(arena, item.node_handle, SyntaxKind.HEADER)
    var hdr_text = _trim(_node_text(arena, hdr)) if hdr.is_valid() else String("")
    var hdr_rel = _find_child_rel_offset(arena, item.node_handle, hdr)
    var hdr_abs = decl_abs_off + UInt32(hdr_rel if hdr_rel >= 0 else 0)

    if case .some(sv) = StructDef.cast(arena, item.node_handle):
        _apply_decorators(arena, sv.decorators(arena), info)
        var pls = sv.param_lists(arena)
        for i in range(len(pls)):
            var raw = _node_text(arena, pls[i].handle)
            var trim_raw = _trim(raw)
            if pls[i].is_type_params(arena):
                _apply_param_names_from_bracket_list(trim_raw, info)
            elif _starts_with(trim_raw, "("):
                var pl_rel = _find_child_rel_offset(arena, hdr, pls[i].handle)
                var pl_abs = hdr_abs + UInt32(pl_rel if pl_rel >= 0 else 0)
                _apply_conformance_list_text(raw, info, list_base_offset=pl_abs)
        _extract_header_where(hdr_text, info)
        _extract_body_members(arena, item.node_handle, info)
    elif case .some(tv) = TraitDef.cast(arena, item.node_handle):
        _apply_decorators(arena, tv.decorators(arena), info)
        var pls = tv.param_lists(arena)
        for i in range(len(pls)):
            var raw = _node_text(arena, pls[i].handle)
            var trim_raw = _trim(raw)
            if pls[i].is_type_params(arena):
                _apply_param_names_from_bracket_list(trim_raw, info)
            elif _starts_with(trim_raw, "("):
                var pl_rel = _find_child_rel_offset(arena, hdr, pls[i].handle)
                var pl_abs = hdr_abs + UInt32(pl_rel if pl_rel >= 0 else 0)
                _apply_conformance_list_text(raw, info, list_base_offset=pl_abs)
        _extract_header_where(hdr_text, info)
        _extract_body_members(arena, item.node_handle, info)
    elif case .some(ev) = EnumDef.cast(arena, item.node_handle):
        _apply_decorators(arena, ev.decorators(arena), info)
        if hdr.is_valid():
            _extract_header_conformances_fallback(hdr_text, info)
            _extract_header_where(hdr_text, info)
        _extract_body_members(arena, item.node_handle, info)
    elif case .some(uv) = UnionDef.cast(arena, item.node_handle):
        _apply_decorators(arena, uv.decorators(arena), info)
        if hdr.is_valid():
            _extract_header_conformances_fallback(hdr_text, info)
            _extract_header_where(hdr_text, info)
        _extract_body_members(arena, item.node_handle, info)
    elif case .some(xv) = ExtensionDef.cast(arena, item.node_handle):
        _ = xv
        var tgt = _parse_extension_header_target(hdr_text, info)
        if tgt.byte_length() > 0:
            info.name = tgt^
        _extract_body_members(arena, item.node_handle, info)

    # Header-level `where` clauses are applied as assumptions during
    # conditional conformance evaluation in `_source_info_implies_trait` and
    # `resolve_deinitability` (`LITOps.cpp:1284-1290`).
    return info^


def _extract_header_conformances_fallback(
    hdr_text: String, mut info: ParsedNominalInfo
):
    var s = _trim(hdr_text)
    if _ends_with(s, ":"):
        var _t25 = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[: len(s.as_bytes()) - 1]))
        s = _t25^
    var wpos = _find_top_level_keyword(s, "where")
    if wpos >= 0:
        var _t26 = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[:wpos]))
        s = _t26^
    var lb = _find_top_level_char(s, UInt8(ord("[")))
    var lp = _find_top_level_char(s, UInt8(ord("(")))
    if lb >= 0 and (lp < 0 or lb < lp):
        var rb = _find_top_level_char(s, UInt8(ord("]")))
        if rb > lb:
            _apply_param_names_from_bracket_list(
                String(StringSpan(unsafe_from_utf8=s.as_bytes()[lb : rb + 1])),
                info,
            )
            var rest = String(StringSpan(unsafe_from_utf8=s.as_bytes()[rb + 1 :]))
            var lp2 = _find_top_level_char(rest, UInt8(ord("(")))
            if lp2 >= 0:
                _apply_conformance_list_text(
                    String(StringSpan(unsafe_from_utf8=rest.as_bytes()[lp2:])),
                    info,
                )
            return
    if lp >= 0:
        _apply_conformance_list_text(
            String(StringSpan(unsafe_from_utf8=s.as_bytes()[lp:])), info
        )


# ===-----------------------------------------------------------------------===#
# QueryDb memoization helpers
# ===-----------------------------------------------------------------------===#


def _base_image_input_key() -> QueryKey:
    return QueryKey.make(QUERY_KIND_INPUT, _BASE_IMAGE_INPUT_RAW_ID, UInt64(0))


def _file_input_key(file_id: FileId) -> QueryKey:
    return QueryKey.make(QUERY_KIND_INPUT, UInt64(file_id.raw), UInt64(0))


def _conforms_decl_key(type_decl: DeclId, trait_decl: DeclId) -> QueryKey:
    return QueryKey.make(
        QUERY_KIND_CONFORMS, UInt64(type_decl.raw), UInt64(trait_decl.raw)
    )


def _conforms_type_key(type_id: TypeId, trait_id: TypeId) -> QueryKey:
    return QueryKey.make(
        QUERY_KIND_CONFORMS,
        _KEY_TYPE_TAG | UInt64(type_id.raw),
        _KEY_TYPE_TAG | UInt64(trait_id.raw),
    )


def _is_subtrait_decl_key(sub_decl: DeclId, sup_decl: DeclId) -> QueryKey:
    return QueryKey.make(
        QUERY_KIND_IS_SUBTRAIT, UInt64(sub_decl.raw), UInt64(sup_decl.raw)
    )


def _conforms_name_key(type_name: String, trait_name: String) -> QueryKey:
    var th = fnv1a_64_str(type_name) & UInt64(0x3FFF_FFFF_FFFF_FFFF)
    var rh = fnv1a_64_str(trait_name) & UInt64(0x3FFF_FFFF_FFFF_FFFF)
    return QueryKey.make(
        QUERY_KIND_CONFORMS,
        _KEY_NAME_TAG | th,
        _KEY_NAME_TAG | rh,
    )


def _encode_conformance_payload(res: ConformanceResult) -> QueryPayload:
    if res.is_conforms():
        return QueryPayload.empty(tag=_PAYLOAD_CONFORMS)
    return QueryPayload.from_string(res.reason, tag=_PAYLOAD_DOES_NOT_CONFORM)


def _decode_conformance_payload(
    tag: UInt32, msg: String
) -> ConformanceResult:
    if tag == _PAYLOAD_CONFORMS:
        return ConformanceResult.conforms()
    return ConformanceResult.does_not_conform(msg)


# ===-----------------------------------------------------------------------===#
# BaseImage type / decl resolution helpers
# ===-----------------------------------------------------------------------===#


def _is_decl_in_prelude_imports(img: FrozenBaseImage, target_decl: UInt32, name: StringSpan[_]) -> Bool:
    var mods = img.modules()
    var target_mod: UInt32 = INVALID_RAW_ID
    if case .some(drec) = img.decl_record(target_decl):
        target_mod = drec.module_id
    var target_mod_fq = String("")
    if target_mod != INVALID_RAW_ID:
        if case .some(mrec) = img.module_record(target_mod):
            target_mod_fq = String(img.get_str(mrec.qualified_name_sym))
    for mi in range(len(mods)):
        var mq = img.get_str(mods[mi].qualified_name_sym)
        if mq != "std.prelude" and mq != "std.prelude.__init__":
            continue
        var imps = img.imports_for_module(mods[mi].module_id)
        for ii in range(len(imps)):
            var imp = imps[ii]
            if img.get_str(imp.export_name_sym) != name:
                continue
            var src_mod = String(img.get_str(imp.source_module_sym))
            if src_mod.byte_length() > 0 and (
                target_mod_fq == src_mod
                or target_mod_fq.startswith(String(src_mod, "."))
            ):
                return True
    return False


def _find_base_struct_by_short_name(
    img: FrozenBaseImage, name: StringSpan[_]
) -> UInt32:
    var cands = img.lookup_decls_by_name_global(name)
    var matches = List[UInt32]()
    for i in range(len(cands)):
        var raw = cands[i].raw
        if case .some(rec) = img.decl_record(raw):
            if (
                rec.kind == CoreDeclKind.STRUCT.code
                or rec.kind == CoreDeclKind.ENUM.code
                or rec.kind == CoreDeclKind.UNION.code
            ):
                matches.append(raw)
    if len(matches) == 0:
        return INVALID_RAW_ID
    if len(matches) == 1:
        return matches[0]
    for i in range(len(matches)):
        if _is_decl_in_prelude_imports(img, matches[i], name):
            return matches[i]
    return matches[0]


def _find_preferred_base_struct_decl(
    img: FrozenBaseImage, name: StringSpan[_], preferred_fq: StringSpan[_]
) -> UInt32:
    var cands = img.lookup_decls_by_name_global(name)
    var fallback: UInt32 = INVALID_RAW_ID
    for i in range(len(cands)):
        var raw = cands[i].raw
        if case .some(rec) = img.decl_record(raw):
            if (
                rec.kind == CoreDeclKind.STRUCT.code
                or rec.kind == CoreDeclKind.ENUM.code
                or rec.kind == CoreDeclKind.UNION.code
            ):
                if img.get_str(rec.qualified_name_sym) == preferred_fq:
                    return raw
                if fallback == INVALID_RAW_ID:
                    fallback = raw
    return fallback


def _find_preferred_base_trait_decl(
    img: FrozenBaseImage, name: StringSpan[_]
) -> UInt32:
    var cands = img.lookup_decls_by_name_global(name)
    var fallback: UInt32 = INVALID_RAW_ID
    for i in range(len(cands)):
        var raw = cands[i].raw
        if case .some(rec) = img.decl_record(raw):
            if rec.kind == CoreDeclKind.TRAIT.code:
                var fq = String(img.get_str(rec.qualified_name_sym))
                if _starts_with(fq, "std.traits.") or _starts_with(fq, "std.builtin."):
                    return raw
                if fallback == INVALID_RAW_ID:
                    fallback = raw
    return fallback


def _resolve_base_type_to_decl(
    img: FrozenBaseImage, type_id: UInt32, mut depth: Int
) -> Tuple[UInt32, String]:
    """Unwrap `META_TYPE`, `REF`, `ALIAS_REF`, and primitive `CoreTypeKind` in `FrozenBaseImage`."""
    var cur = type_id
    var display_name = String("")
    var seen = List[UInt32]()
    while cur != INVALID_RAW_ID and depth < 32:
        for i in range(len(seen)):
            if seen[i] == cur:
                return (INVALID_RAW_ID, display_name^)
        seen.append(cur)
        depth += 1
        var opt = img.type_record(cur)
        if not opt:
            return (INVALID_RAW_ID, display_name^)
        var rec = opt.unsafe_value()
        var k = CoreTypeKind(rec.kind)
        if display_name.byte_length() == 0:
            if k == CoreTypeKind.ALIAS_REF and rec.name_sym != INVALID_RAW_ID:
                display_name = String(img.get_str(rec.name_sym))
            elif (
                (k == CoreTypeKind.STRUCT or k == CoreTypeKind.TRAIT or k == CoreTypeKind.ENUM or k == CoreTypeKind.UNION)
                and rec.name_sym != INVALID_RAW_ID
            ):
                display_name = String(img.get_str(rec.name_sym))

        if k == CoreTypeKind.META_TYPE or k == CoreTypeKind.REF:
            cur = rec.primary_type
            continue
        if k == CoreTypeKind.ALIAS_REF:
            if rec.primary_type != INVALID_RAW_ID and rec.primary_type != cur:
                cur = rec.primary_type
                continue
            if rec.decl_id != INVALID_RAW_ID:
                return (rec.decl_id, display_name^)
            return (INVALID_RAW_ID, display_name^)
        if (
            k == CoreTypeKind.STRUCT
            or k == CoreTypeKind.TRAIT
            or k == CoreTypeKind.ENUM
            or k == CoreTypeKind.UNION
        ):
            if rec.decl_id != INVALID_RAW_ID:
                return (rec.decl_id, display_name^)
            if rec.name_sym != INVALID_RAW_ID:
                var nm = String(img.get_str(rec.name_sym))
                if k == CoreTypeKind.TRAIT:
                    return (_find_preferred_base_trait_decl(img, nm), display_name^)
                return (_find_preferred_base_struct_decl(img, nm, nm), display_name^)
            return (INVALID_RAW_ID, display_name^)
        if k == CoreTypeKind.SIMD:
            var nm = display_name if display_name.byte_length() > 0 else String("SIMD")
            if rec.decl_id != INVALID_RAW_ID:
                return (rec.decl_id, nm^)
            return (_find_base_struct_by_short_name(img, "SIMD"), nm^)
        if k == CoreTypeKind.BOOL:
            var nm = display_name if display_name.byte_length() > 0 else String("Bool")
            if rec.decl_id != INVALID_RAW_ID:
                return (rec.decl_id, nm^)
            return (_find_base_struct_by_short_name(img, "Bool"), nm^)
        if k == CoreTypeKind.INT:
            var nm = display_name if display_name.byte_length() > 0 else String("Int")
            if rec.decl_id != INVALID_RAW_ID:
                return (rec.decl_id, nm^)
            return (_find_base_struct_by_short_name(img, "SIMD"), nm^)
        if k == CoreTypeKind.FLOAT:
            var nm = display_name if display_name.byte_length() > 0 else String("Float")
            if rec.decl_id != INVALID_RAW_ID:
                return (rec.decl_id, nm^)
            return (_find_base_struct_by_short_name(img, "SIMD"), nm^)
        if k == CoreTypeKind.LIST_TYPE:
            var nm = display_name if display_name.byte_length() > 0 else String("List")
            if rec.decl_id != INVALID_RAW_ID:
                return (rec.decl_id, nm^)
            return (_find_base_struct_by_short_name(img, "List"), nm^)
        if k == CoreTypeKind.TUPLE:
            var nm = display_name if display_name.byte_length() > 0 else String("Tuple")
            if rec.decl_id != INVALID_RAW_ID:
                return (rec.decl_id, nm^)
            return (_find_base_struct_by_short_name(img, "Tuple"), nm^)
        if k == CoreTypeKind.ARRAY:
            var nm = display_name if display_name.byte_length() > 0 else String("Array")
            if rec.decl_id != INVALID_RAW_ID:
                return (rec.decl_id, nm^)
            return (_find_base_struct_by_short_name(img, "Array"), nm^)
        if k == CoreTypeKind.INT_LITERAL:
            if rec.decl_id != INVALID_RAW_ID:
                return (rec.decl_id, String("IntLiteral"))
            return (_find_base_struct_by_short_name(img, "IntLiteral"), String("IntLiteral"))
        if k == CoreTypeKind.FLOAT_LITERAL:
            if rec.decl_id != INVALID_RAW_ID:
                return (rec.decl_id, String("FloatLiteral"))
            return (_find_base_struct_by_short_name(img, "FloatLiteral"), String("FloatLiteral"))
        if k == CoreTypeKind.STRING_LITERAL:
            if rec.decl_id != INVALID_RAW_ID:
                return (rec.decl_id, String("StringLiteral"))
            return (_find_base_struct_by_short_name(img, "StringLiteral"), String("StringLiteral"))
        return (INVALID_RAW_ID, display_name^)
    return (INVALID_RAW_ID, display_name^)


def _resolve_base_decl_idx_unwrap_alias(
    img: FrozenBaseImage, base_decl_idx: UInt32
) -> Tuple[UInt32, String]:
    """If `base_decl_idx` is an `ALIAS` (e.g. `std.simd.Int`), unwrap to its target struct/trait."""
    var cur = base_decl_idx
    var display_name = String("")
    var seen = List[UInt32]()
    for _ in range(16):
        if cur == INVALID_RAW_ID:
            break
        for si in range(len(seen)):
            if seen[si] == cur:
                return (INVALID_RAW_ID, display_name^)
        seen.append(cur)
        var d_opt = img.decl_record(cur)
        if not d_opt:
            return (INVALID_RAW_ID, display_name^)
        var d = d_opt.unsafe_value()
        if display_name.byte_length() == 0:
            display_name = String(img.get_str(d.name_sym))
        if d.kind != CoreDeclKind.ALIAS.code:
            return (cur, display_name^)
        # Follow alias `type_id` (e.g. `Int` -> `META_TYPE -> ALIAS_REF(Int) -> SIMD`).
        var depth = 0
        var resolved = _resolve_base_type_to_decl(img, d.type_id, depth)
        if resolved[0] != INVALID_RAW_ID and resolved[0] != cur:
            return (resolved[0], display_name^)
        # Fallback: follow `value_expr` if it names a type string.
        if d.value_expr != INVALID_RAW_ID:
            var vstr = img.format_param_expr(d.value_expr, quote_strings=False)
            var head = _split_generic_head_args(vstr)[0]
            if head.byte_length() > 0 and head != display_name:
                var found = _find_preferred_base_struct_decl(img, head, head)
                if found != INVALID_RAW_ID and found != cur:
                    cur = found
                    continue
        break
    return (cur, display_name^)


def _base_decl_is_subtrait(
    img: FrozenBaseImage, sub_idx: UInt32, sup_idx: UInt32
) -> Bool:
    """BFS over `CONF_PARENT_TRAIT` edges in `FrozenBaseImage` with cycle safety."""
    if sub_idx == INVALID_RAW_ID or sup_idx == INVALID_RAW_ID:
        return False
    if sub_idx == sup_idx:
        return True
    if case .some(sup_rec) = img.decl_record(sup_idx):
        if img.get_str(sup_rec.name_sym) == "AnyType":
            return True
    var queue = List[UInt32]()
    var visited = List[UInt32]()
    queue.append(sub_idx)
    visited.append(sub_idx)
    var head = 0
    while head < len(queue):
        var cur = queue[head]
        head += 1
        var cfs = img.decl_conformances(cur)
        for i in range(len(cfs)):
            var cf = cfs[i]
            if cf.trait_decl == INVALID_RAW_ID:
                continue
            if cf.kind != CONF_PARENT_TRAIT and cf.kind != CONF_IMPLEMENTS:
                continue
            if cf.trait_decl == sup_idx:
                return True
            var already = False
            for vi in range(len(visited)):
                if visited[vi] == cf.trait_decl:
                    already = True
                    break
            if not already:
                visited.append(cf.trait_decl)
                queue.append(cf.trait_decl)
    return False


def _base_extensions_for_subject(
    img: FrozenBaseImage, subject_name: String, trait_idx: UInt32
) -> Bool:
    """Check `CoreDeclKind.EXTENSION` records named `extension:<subject_name>` in `FrozenBaseImage`."""
    var ext_name = String("extension:", subject_name)
    var cands = img.lookup_decls_by_name_global(ext_name)
    for i in range(len(cands)):
        var raw = cands[i].raw
        if case .some(rec) = img.decl_record(raw):
            if rec.kind != CoreDeclKind.EXTENSION.code:
                continue
            var cfs = img.decl_conformances(raw)
            for ci in range(len(cfs)):
                var td = cfs[ci].trait_decl
                if td == trait_idx:
                    return True
                if td != INVALID_RAW_ID and _base_decl_is_subtrait(img, td, trait_idx):
                    return True
    return False


# upstream: Mojo/lib/MojoParser/Traits.cpp:doesNominalTypeConformToUncached
def _check_base_decl_conforms(
    img: FrozenBaseImage,
    subject_raw: UInt32,
    trait_raw: UInt32,
) -> ConformanceResult:
    """Evaluate conformance between two `FrozenBaseImage` declaration indices."""
    if subject_raw == INVALID_RAW_ID or trait_raw == INVALID_RAW_ID:
        return ConformanceResult.indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT,
            "missing base-image declaration",
        )

    var s_unwrapped = _resolve_base_decl_idx_unwrap_alias(img, subject_raw)
    var t_unwrapped = _resolve_base_decl_idx_unwrap_alias(img, trait_raw)
    var s_idx = s_unwrapped[0]
    var t_idx = t_unwrapped[0]
    var s_name = s_unwrapped[1]
    var t_name = t_unwrapped[1]

    if s_idx == INVALID_RAW_ID or t_idx == INVALID_RAW_ID:
        return ConformanceResult.indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT,
            "unresolved base-image alias target",
        )

    # `AnyType` is the universal root trait.
    if _is_any_type_name(t_name):
        return ConformanceResult.conforms()

    if s_idx == t_idx:
        return ConformanceResult.conforms()

    var s_rec_opt = img.decl_record(s_idx)
    if not s_rec_opt:
        return ConformanceResult.indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    var s_rec = s_rec_opt.unsafe_value()

    # Trait-to-trait subtyping.
    if s_rec.kind == CoreDeclKind.TRAIT.code:
        if _base_decl_is_subtrait(img, s_idx, t_idx):
            return ConformanceResult.conforms()
        return ConformanceResult.does_not_conform(
            String("'", s_name, "' does not refine trait '", t_name, "'")
        )

    # Direct O(log N) lookup on the conformance index first.
    if case .some(cf) = img.conforms_lookup(s_idx, t_idx):
        if cf.kind != CONF_CONDITIONAL and cf.constraint_count == 0:
            return ConformanceResult.conforms()
        # Conditional conformance recorded in `std.mojoc` whose full predicate
        # operand tree is opaque in `lower.mojo` -> return INDETERMINATE rather
        # than risking a false negative or false positive.
        var ccs = img.conformance_constraints(cf)
        var detail = String(
            "conditional conformance of '", s_name, "' to '", t_name, "' depends on symbolic parameters"
        )
        var res = ConformanceResult.indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM, detail
        )
        for ci in range(len(ccs)):
            var pstr = img.format_param_expr(ccs[ci].prop_expr)
            if pstr.byte_length() > 0:
                res.notes.append(String("unproven constraint: ", pstr))
        return res^

    # Transitive check via `CONF_PARENT_TRAIT` edges from any unconditional direct conformance.
    var saw_conditional = False
    var cfs = img.decl_conformances(s_idx)
    for i in range(len(cfs)):
        var cf = cfs[i]
        if cf.trait_decl == INVALID_RAW_ID:
            continue
        if cf.trait_decl == t_idx:
            if cf.kind != CONF_CONDITIONAL and cf.constraint_count == 0:
                return ConformanceResult.conforms()
            saw_conditional = True
            continue
        if cf.kind == CONF_CONDITIONAL or cf.constraint_count > 0:
            if _base_decl_is_subtrait(img, cf.trait_decl, t_idx):
                saw_conditional = True
            continue
        if _base_decl_is_subtrait(img, cf.trait_decl, t_idx):
            return ConformanceResult.conforms()

    # Check `__extension` blocks in `FrozenBaseImage`.
    if _base_extensions_for_subject(img, s_name, t_idx):
        return ConformanceResult.conforms()
    var real_sname = String(img.get_str(s_rec.name_sym))
    if real_sname != s_name and _base_extensions_for_subject(img, real_sname, t_idx):
        return ConformanceResult.conforms()

    if saw_conditional:
        return ConformanceResult.indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM,
            String(
                "conditional conformance of '",
                s_name,
                "' to '",
                t_name,
                "' could not be decided without concrete parameter bindings",
            ),
        )

    return ConformanceResult.does_not_conform(
        String("'", s_name, "' does not conform to '", t_name, "'")
    )


# ===-----------------------------------------------------------------------===#
# Source CST lookup & extension gathering (orphan rule)
# ===-----------------------------------------------------------------------===#


def _collect_source_info_for_decl(
    mut ctx: ResolverContext, decl_id: DeclId
) -> Optional[ParsedNominalInfo]:
    var bind_opt = ctx.state._decl_bindings.find(decl_id)
    if not bind_opt:
        return None
    var bind = bind_opt.value().copy()
    if bind.source_kind != SYMBOL_ORIGIN_SOURCE or not bind.file_id.is_valid():
        return None
    var it_res = load_module_item_tree(ctx, bind.file_id)
    if not it_res.is_known():
        return None
    var it = it_res.value.value().copy()
    var gt_opt = ctx.state._green_trees.find(bind.file_id)
    var idx = Int(bind.item_idx)
    if not gt_opt or idx < 0 or idx >= len(it.items):
        return None
    var nm = ctx.state.sym_interner.resolve(it.items[idx].name)
    var abs_off = _find_item_abs_offset(
        gt_opt.value().arena[], gt_opt.value().root, it.items[idx].node_handle
    )
    return Optional(
        parse_nominal_info_from_cst(
            gt_opt.value().arena[],
            it.items[idx],
            nm,
            decl_id,
            bind.file_id,
            decl_abs_off=abs_off,
        )
    )


# upstream: Mojo/lib/MojoParser/Traits.cpp:doesNominalTypeConformToUncached (lines 1084-1133)
def _collect_source_extensions(
    mut ctx: ResolverContext,
    file_ids: List[FileId],
    target_name: String,
) -> List[ParsedNominalInfo]:
    """Gather all `__extension <target_name>` blocks across candidate source files."""
    var out = List[ParsedNominalInfo]()
    var target_leaf = _base_trait_leaf(target_name)
    var seen_files = List[FileId]()
    for fi in range(len(file_ids)):
        var fid = file_ids[fi]
        if not fid.is_valid():
            continue
        var dup = False
        for si in range(len(seen_files)):
            if seen_files[si] == fid:
                dup = True
                break
        if dup:
            continue
        seen_files.append(fid)
        var it_res = load_module_item_tree(ctx, fid)
        if not it_res.is_known():
            continue
        var it = it_res.value.value().copy()
        var gt_opt = ctx.state._green_trees.find(fid)
        if not gt_opt:
            continue
        for i in range(len(it.items)):
            if it.items[i].kind != ItemKind.EXTENSION:
                continue
            var nm = ctx.state.sym_interner.resolve(it.items[i].name)
            var parsed = parse_nominal_info_from_cst(
                gt_opt.value().arena[], it.items[i], nm, DeclId.INVALID, fid
            )
            if _base_trait_leaf(parsed.name) == target_leaf:
                out.append(parsed^)
    return out^


def _find_decl_info_by_name_in_scope(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    raw_name: String,
) -> Tuple[Optional[ResolvedSymbol], Optional[ParsedNominalInfo]]:
    var parts = _split_generic_head_args(raw_name)
    var head = _trim(parts[0])
    if head.byte_length() == 0:
        return (None, None)
    var res = resolve_path(ctx, scope, head)
    if not res.is_known():
        return (None, None)
    var syms = res.value.value().copy()
    if len(syms) == 0:
        return (None, None)
    var sym = syms[0].copy()
    var info = _collect_source_info_for_decl(ctx, sym.decl_id)
    return (Optional(sym^), info^)


# ===-----------------------------------------------------------------------===#
# Recursive conformance & subtrait evaluation (with cycle safety)
# ===-----------------------------------------------------------------------===#


def _has_visited(visited: List[String], key: String) -> Bool:
    for i in range(len(visited)):
        if visited[i] == key:
            return True
    return False


def _eval_simple_condition_for_conformance(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    state: InferenceState,
    cond_raw: String,
    else_msg: String,
    assumptions: List[String],
    mut visited: List[String],
) -> ConformanceResult:
    """Evaluate a conditional conformance `where` expression (supports `conforms_to`, `and`, `or`, `not`, cmps)."""
    var s = _strip_outer_parens(cond_raw)
    if s.byte_length() == 0 or s == "True":
        return ConformanceResult.conforms()
    if s == "False":
        var msg = else_msg if else_msg.byte_length() > 0 else String("constraint evaluated to False")
        return ConformanceResult.does_not_conform(msg)

    # Check direct assumption hit / contradiction.
    for ai in range(len(assumptions)):
        var a = _strip_outer_parens(assumptions[ai])
        if a == s:
            return ConformanceResult.conforms()
        if _starts_with(a, "not "):
            var inner = _strip_outer_parens(
                String(StringSpan(unsafe_from_utf8=a.as_bytes()[4:]))
            )
            if inner == s:
                var msg = else_msg if else_msg.byte_length() > 0 else String(
                    "contradicted by assumption '", a, "'"
                )
                return ConformanceResult.does_not_conform(msg)

    # Boolean `or` at top level.
    var or_pos = _find_top_level_keyword(s, "or")
    if or_pos >= 0:
        var lhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[:or_pos]))
        var rhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[or_pos + 2 :]))
        var lr = _eval_simple_condition_for_conformance(
            ctx, scope, state, lhs, else_msg, assumptions, visited
        )
        if lr.is_conforms():
            return lr^
        var rr = _eval_simple_condition_for_conformance(
            ctx, scope, state, rhs, else_msg, assumptions, visited
        )
        if rr.is_conforms():
            return rr^
        if lr.is_indeterminate() or rr.is_indeterminate():
            return ConformanceResult.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM,
                String("unproven constraint: ", s),
            )
        return lr.conjoin(rr)

    # Boolean `and` at top level.
    var and_pos = _find_top_level_keyword(s, "and")
    if and_pos >= 0:
        var lhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[:and_pos]))
        var rhs = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[and_pos + 3 :]))
        var lr = _eval_simple_condition_for_conformance(
            ctx, scope, state, lhs, else_msg, assumptions, visited
        )
        if lr.is_does_not_conform():
            return lr^
        var rr = _eval_simple_condition_for_conformance(
            ctx, scope, state, rhs, else_msg, assumptions, visited
        )
        return lr.conjoin(rr)

    # Leading `not`.
    if _starts_with(s, "not ") or _starts_with(s, "not\t"):
        var inner = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[3:]))
        var ir = _eval_simple_condition_for_conformance(
            ctx, scope, state, inner, "", assumptions, visited
        )
        if ir.is_conforms():
            var msg = else_msg if else_msg.byte_length() > 0 else String(
                "constraint '", s, "' evaluated to False"
            )
            return ConformanceResult.does_not_conform(msg)
        if ir.is_does_not_conform():
            return ConformanceResult.conforms()
        return ir^

    # `conforms_to(Subj, Trait)`
    if _starts_with(s, "conforms_to"):
        var lp = _find_top_level_char(s, UInt8(ord("(")))
        var rp = _find_top_level_char(s, UInt8(ord(")")))
        if lp >= 0 and rp > lp:
            var inner = _trim(StringSpan(unsafe_from_utf8=s.as_bytes()[lp + 1 : rp]))
            var args = _split_top_level_char(inner, UInt8(ord(",")))
            if len(args) == 2:
                var subj = _substitute_param_name(ctx, state, args[0])
                var tr = _substitute_param_name(ctx, state, args[1])
                var res = _conforms_by_name_impl(
                    ctx, scope, subj, tr, state, assumptions, visited
                )
                if res.is_does_not_conform() and else_msg.byte_length() > 0:
                    return ConformanceResult.does_not_conform_with_notes(
                        else_msg,
                        _append_note_copy(
                            res.notes,
                            String("constraint '", s, "' failed: ", else_msg),
                        ),
                    )
                return res^

    # Numeric / equality comparison (`==`, `!=`, `<=`, `>=`, `<`, `>`).
    var cmp_res = _eval_simple_comparison(ctx, state, s, else_msg)
    if cmp_res:
        return cmp_res.value().copy()

    return ConformanceResult.indeterminate(
        IndeterminateReason.SYMBOLIC_PARAM,
        String("unproven constraint: ", s),
    )


def _append_note_copy(notes: List[String], extra: String) -> List[String]:
    var out = notes.copy()
    _append_unique(out, extra)
    return out^


def _state_is_empty(state: InferenceState) -> Bool:
    return len(state.bindings) == 0 and len(state.metavars) == 0


def _substitute_param_name(
    ctx: ResolverContext, state: InferenceState, raw: String
) -> String:
    var s = _trim(raw)
    if s.byte_length() == 0:
        return s^
    if case .some(sym) = ctx.state.sym_interner.lookup(s):
        if case .some(b) = lookup_param(state, sym):
            if b.is_indeterminate:
                return s^
            if b.is_bound and b.type_id.is_valid():
                if ctx.state.base_image:
                    var fmt = ctx.state.base_image.value().format_type(b.type_id.raw)
                    if fmt.byte_length() > 0:
                        return fmt^
            if b.is_bound and b.value_expr.is_valid():
                if ctx.state.base_image:
                    var pfmt = ctx.state.base_image.value().format_param_expr(
                        b.value_expr.raw, quote_strings=False
                    )
                    if pfmt.byte_length() > 0:
                        return pfmt^
    return s^


def _parse_int_literal(raw: String) -> Optional[Int64]:
    var s = _trim(raw)
    var b = s.as_bytes()
    if len(b) == 0:
        return None
    var neg = False
    var i = 0
    if b[0] == UInt8(ord("-")):
        neg = True
        i = 1
    elif b[0] == UInt8(ord("+")):
        i = 1
    if i >= len(b):
        return None
    var acc: Int64 = 0
    while i < len(b):
        var ch = b[i]
        if ch == UInt8(ord("_")):
            i += 1
            continue
        if ch < UInt8(ord("0")) or ch > UInt8(ord("9")):
            return None
        acc = acc * 10 + Int64(ch - UInt8(ord("0")))
        i += 1
    return Optional(-acc if neg else acc)


def _find_top_level_op(raw: String, op: StaticString) -> Int:
    var b = raw.as_bytes()
    var ob = op.as_bytes()
    var depth = 0
    var in_q: UInt8 = 0
    var escaped = False
    for i in range(len(b)):
        var ch = b[i]
        if in_q != 0:
            if escaped:
                escaped = False
            elif ch == UInt8(ord("\\")):
                escaped = True
            elif ch == in_q:
                in_q = 0
            continue
        if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
            in_q = ch
            continue
        if ch == UInt8(ord("(")) or ch == UInt8(ord("[")) or ch == UInt8(ord("{")):
            depth += 1
        elif ch == UInt8(ord(")")) or ch == UInt8(ord("]")) or ch == UInt8(ord("}")):
            if depth > 0:
                depth -= 1
        elif depth == 0 and i + len(ob) <= len(b):
            var ok = True
            for j in range(len(ob)):
                if b[i + j] != ob[j]:
                    ok = False
                    break
            if ok:
                # Guard `<`/`>` against matching `<=`/`>=`/`<<`/`>>`.
                if len(ob) == 1 and (ob[0] == UInt8(ord("<")) or ob[0] == UInt8(ord(">"))):
                    if i + 1 < len(b) and (
                        b[i + 1] == UInt8(ord("=")) or b[i + 1] == ob[0]
                    ):
                        continue
                    if i > 0 and b[i - 1] == ob[0]:
                        continue
                return i
    return -1


# upstream: Mojo/stdlib/std/memory/address_space.mojo:45-69, 114-129
def _as_disc_for_cmp(raw: String) -> Int:
    var t = _strip_outer_parens(raw)
    if (
        t == "0"
        or t == "AddressSpace(0)"
        or t == ".generic"
        or t == "AddressSpace.generic"
        or t == "AddressSpace.GENERIC"
        or t == ".GENERIC"
    ):
        return 0
    if (
        t == "1"
        or t == "AddressSpace(1)"
        or t == ".global"
        or t == "AddressSpace.global"
        or t == "AddressSpace.GLOBAL"
        or t == ".GLOBAL"
        or t == "AddressSpace.`global`"
    ):
        return 1
    if (
        t == "3"
        or t == "AddressSpace(3)"
        or t == ".shared"
        or t == "AddressSpace.shared"
        or t == "AddressSpace.SHARED"
        or t == ".SHARED"
    ):
        return 2
    if (
        t == "4"
        or t == "AddressSpace(4)"
        or t == ".constant"
        or t == "AddressSpace.constant"
        or t == "AddressSpace.CONSTANT"
        or t == ".CONSTANT"
    ):
        return 3
    if (
        t == "5"
        or t == "AddressSpace(5)"
        or t == ".local"
        or t == "AddressSpace.local"
        or t == "AddressSpace.LOCAL"
        or t == ".LOCAL"
    ):
        return 4
    if (
        t == "7"
        or t == "AddressSpace(7)"
        or t == ".shared_cluster"
        or t == "AddressSpace.shared_cluster"
        or t == "AddressSpace.SHARED_CLUSTER"
    ):
        return 5
    if (
        t == "8"
        or t == "AddressSpace(8)"
        or t == ".buffer_resource"
        or t == "AddressSpace.buffer_resource"
        or t == "AddressSpace.BUFFER_RESOURCE"
    ):
        return 6
    return -1


def _eval_simple_comparison(
    ctx: ResolverContext,
    state: InferenceState,
    raw: String,
    else_msg: String,
) -> Optional[ConformanceResult]:
    var ops = List[StaticString]()
    ops.append("==")
    ops.append("!=")
    ops.append("<=")
    ops.append(">=")
    ops.append("<")
    ops.append(">")
    for oi in range(len(ops)):
        var op = ops[oi]
        var pos = _find_top_level_op(raw, op)
        if pos < 0:
            continue
        var lb = _trim(StringSpan(unsafe_from_utf8=raw.as_bytes()[:pos]))
        var rb = _trim(
            StringSpan(unsafe_from_utf8=raw.as_bytes()[pos + len(op.as_bytes()) :])
        )
        var lhs = _substitute_param_name(ctx, state, lb)
        var rhs = _substitute_param_name(ctx, state, rb)
        var li = _parse_int_literal(lhs)
        var ri = _parse_int_literal(rhs)
        if li and ri:
            var a = li.value()
            var b = ri.value()
            var ok = False
            if op == "==":
                ok = a == b
            elif op == "!=":
                ok = a != b
            elif op == "<=":
                ok = a <= b
            elif op == ">=":
                ok = a >= b
            elif op == "<":
                ok = a < b
            elif op == ">":
                ok = a > b
            if ok:
                return Optional(ConformanceResult.conforms())
            var msg = else_msg if else_msg.byte_length() > 0 else String(
                "constraint '", lhs, " ", op, " ", rhs, "' evaluated to False"
            )
            return Optional(ConformanceResult.does_not_conform(msg))
        if (op == "==" or op == "!=") and (
            (lhs == "True" or lhs == "False") and (rhs == "True" or rhs == "False")
        ):
            var ok = (lhs == rhs) if op == "==" else (lhs != rhs)
            if ok:
                return Optional(ConformanceResult.conforms())
            var msg = else_msg if else_msg.byte_length() > 0 else String(
                "constraint '", lhs, " ", op, " ", rhs, "' evaluated to False"
            )
            return Optional(ConformanceResult.does_not_conform(msg))
        if op == "==" and lhs == rhs and lhs.byte_length() > 0:
            return Optional(ConformanceResult.conforms())
        if op == "==" or op == "!=":
            var as_l = _as_disc_for_cmp(lhs)
            var as_r = _as_disc_for_cmp(rhs)
            if as_l >= 0 and as_r >= 0:
                var ok = (as_l == as_r) if op == "==" else (as_l != as_r)
                if ok:
                    return Optional(ConformanceResult.conforms())
                var msg = else_msg if else_msg.byte_length() > 0 else String(
                    "constraint '", lhs, " ", op, " ", rhs, "' evaluated to False"
                )
                return Optional(ConformanceResult.does_not_conform(msg))
        # Symbolic comparison cannot be folded statically -> INDETERMINATE.
        return Optional(
            ConformanceResult.indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM,
                String("unproven constraint: ", lhs, " ", op, " ", rhs),
            )
        )
    return None


def _bind_generic_args_into_state(
    mut ctx: ResolverContext,
    param_names: List[String],
    arg_texts: List[String],
    base_state: InferenceState,
) -> Dict[String, String]:
    """Map generic parameter names from a type specialization (e.g. `Box[Int]` -> `T: Int`)."""
    var mapping = Dict[String, String]()
    var n = len(param_names) if len(param_names) < len(arg_texts) else len(arg_texts)
    for i in range(n):
        var pname = param_names[i]
        var atxt = _substitute_param_name(ctx, base_state, arg_texts[i])
        mapping[pname] = atxt
    return mapping^


def _rewrite_condition_with_map(raw: String, mapping: Dict[String, String]) -> String:
    """Substitute identifier tokens in `raw` according to `mapping` (outside quotes)."""
    if len(mapping) == 0:
        return raw
    var b = raw.as_bytes()
    var n = len(b)
    var out = String("")
    var i = 0
    var in_q: UInt8 = 0
    var escaped = False
    while i < n:
        var ch = b[i]
        if in_q != 0:
            out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
            if escaped:
                escaped = False
            elif ch == UInt8(ord("\\")):
                escaped = True
            elif ch == in_q:
                in_q = 0
            i += 1
            continue
        if ch == UInt8(ord('"')) or ch == UInt8(ord("'")):
            in_q = ch
            out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
            i += 1
            continue
        if (
            (ch >= UInt8(ord("a")) and ch <= UInt8(ord("z")))
            or (ch >= UInt8(ord("A")) and ch <= UInt8(ord("Z")))
            or ch == UInt8(ord("_"))
        ):
            var start = i
            i += 1
            while i < n and _is_ident_char(b[i]):
                i += 1
            var ident = String(StringSpan(unsafe_from_utf8=b[start:i]))
            if case .some(rep) = mapping.find(ident):
                out.write(rep)
            else:
                out.write(ident)
            continue
        out.write(StringSpan(unsafe_from_utf8=b[i : i + 1]))
        i += 1
    return out^


def _source_info_implies_trait(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    info: ParsedNominalInfo,
    target_trait: String,
    state: InferenceState,
    assumptions: List[String],
    mut visited: List[String],
    arg_map: Dict[String, String],
) -> ConformanceResult:
    """Check whether a source struct/enum/union/trait `info` satisfies `target_trait`."""
    var target_leaf = _base_trait_leaf(target_trait)
    if target_leaf == "AnyType":
        return ConformanceResult.conforms()

    # Check explicit negated traits first (e.g., `not Deinitable else "..."`).
    if case .some(neg) = info.find_negated(target_leaf):
        var msg = neg.else_message
        if not neg.has_else_message:
            msg = String(
                "'", info.name, "' explicitly opts out of '", target_leaf, "'"
            )
        return ConformanceResult.does_not_conform(msg)

    # Check whether `info.conformances` explicitly declares `Deinitable`.
    var has_explicit_deinitable_entry = False
    if target_leaf == "Deinitable":
        for di in range(len(info.conformances)):
            if _base_trait_leaf(info.conformances[di].trait_name) == "Deinitable":
                has_explicit_deinitable_entry = True
                break

    # Check implicit Mojo 1.3.0 nominal traits (`DeclResolution.cpp:4094-4283`).
    # Implicit `Deinitable` applies ONLY when `Deinitable` is absent from both
    # `negated_traits` and `conformances` (and not `@explicit_destroy`).
    var is_nominal = (
        info.kind == CoreDeclKind.STRUCT
        or info.kind == CoreDeclKind.ENUM
        or info.kind == CoreDeclKind.UNION
    )
    if is_nominal:
        if target_leaf == "Deinitable":
            if info.is_explicit_destroy and not has_explicit_deinitable_entry:
                var msg = info.explicit_destroy_reason
                if not info.has_explicit_destroy_reason:
                    msg = String(
                        "'", info.name, "' is marked @explicit_destroy and does not conform to 'Deinitable'"
                    )
                return ConformanceResult.does_not_conform(msg)
            if not has_explicit_deinitable_entry:
                return ConformanceResult.conforms()
        if target_leaf == "TrivialRegisterPassable":
            # `not Deinitable` suppresses `TrivialRegisterPassable` (`DeclResolution.cpp:4118`).
            if info.is_trivial_register_passable and not info.find_negated("Deinitable") and not info.is_explicit_destroy:
                return ConformanceResult.conforms()
        if target_leaf == "RegisterPassable":
            if info.is_register_passable or info.is_trivial_register_passable:
                return ConformanceResult.conforms()
        if target_leaf == "ImplicitlyCopyable":
            # `not Copyable` suppresses `ImplicitlyCopyable` (`DeclResolution.cpp:4118`).
            if info.is_trivial_register_passable and not info.find_negated("Copyable"):
                return ConformanceResult.conforms()
        if target_leaf == "Copyable":
            if info.is_trivial_register_passable and not info.find_negated("Copyable"):
                return ConformanceResult.conforms()
        if target_leaf == "Movable":
            if info.is_trivial_register_passable and not info.find_negated("Movable"):
                return ConformanceResult.conforms()

    # Forward the nominal decl's own trailing `where` clauses as assumptions
    # so precluded conditions (e.g. `Deinitable where not (n > 0)` under
    # `where n > 0`) evaluate as `DOES_NOT_CONFORM` (`LITOps.cpp:1284-1290`).
    var eff_assumptions = assumptions.copy()
    for hwi in range(len(info.header_where_clauses)):
        var parts = _split_top_level_and(info.header_where_clauses[hwi])
        for pi in range(len(parts)):
            _append_unique(eff_assumptions, parts[pi])

    # Check explicit declared conformances & parent traits (direct + transitive).
    var best = ConformanceResult.does_not_conform(
        String("'", info.name, "' does not conform to '", target_leaf, "'")
    )
    var saw_indet = False
    var indet_res = ConformanceResult.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
    var saw_cond_fail = False
    var cond_fail_res = ConformanceResult.does_not_conform("")

    for i in range(len(info.conformances)):
        var cf = info.conformances[i].copy()
        var prov_leaf = _base_trait_leaf(cf.trait_name)
        var matches = prov_leaf == target_leaf
        if not matches:
            matches = _is_subtrait_by_name_impl(
                ctx, scope, cf.trait_name, target_leaf, visited
            )
        if not matches:
            continue

        if cf.condition.byte_length() == 0:
            if target_leaf == "Deinitable" and info.is_explicit_destroy:
                var msg = info.explicit_destroy_reason
                if not info.has_explicit_destroy_reason:
                    msg = String(
                        "'", info.name, "' is marked @explicit_destroy and does not conform to 'Deinitable'"
                    )
                return ConformanceResult.does_not_conform(msg)
            return ConformanceResult.conforms()

        var rewritten = _rewrite_condition_with_map(cf.condition, arg_map)
        var eff_else = cf.else_message
        if (
            not cf.has_else_message
            and target_leaf == "Deinitable"
            and info.has_explicit_destroy_reason
        ):
            eff_else = info.explicit_destroy_reason
        var cres = _eval_simple_condition_for_conformance(
            ctx, scope, state, rewritten, eff_else, eff_assumptions, visited
        )
        if cres.is_conforms():
            return ConformanceResult.conforms()
        if cres.is_indeterminate():
            var un_msg = String("unproven constraint")
            if cf.has_else_message and cf.else_message.byte_length() > 0:
                un_msg.write(": ", cf.else_message)
            _append_unique_conf_note(
                cres.located_notes,
                ConformanceNote(
                    un_msg,
                    info.file_id,
                    cf.clause_start,
                    cf.clause_end,
                    rewritten,
                    is_unproven=True,
                ),
            )
            if not saw_indet:
                saw_indet = True
                indet_res = cres^
            else:
                indet_res = indet_res.conjoin(cres)
        else:
            var fl_msg = String("failed constraint")
            if cf.has_else_message and cf.else_message.byte_length() > 0:
                fl_msg.write(": ", cf.else_message)
            elif (
                target_leaf == "Deinitable"
                and info.has_explicit_destroy_reason
                and info.explicit_destroy_reason.byte_length() > 0
            ):
                fl_msg.write(": ", info.explicit_destroy_reason)
            _append_unique_conf_note(
                cres.located_notes,
                ConformanceNote(
                    fl_msg,
                    info.file_id,
                    cf.clause_start,
                    cf.clause_end,
                    rewritten,
                    is_unproven=False,
                ),
            )
            if not saw_cond_fail:
                saw_cond_fail = True
                cond_fail_res = cres^
            else:
                cond_fail_res = cond_fail_res.conjoin(cres)

    if saw_cond_fail:
        return cond_fail_res^
    if saw_indet:
        return indet_res^
    return best^


def _check_extensions_for_type(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    target_name: String,
    target_leaf_trait: String,
    state: InferenceState,
    assumptions: List[String],
    mut visited: List[String],
    arg_map: Dict[String, String],
    subject_file_id: FileId,
    trait_file_id: FileId,
) -> Optional[ConformanceResult]:
    var files = List[FileId]()
    if subject_file_id.is_valid():
        files.append(subject_file_id)
    if trait_file_id.is_valid():
        files.append(trait_file_id)
    if scope.file_id.is_valid():
        files.append(scope.file_id)
    var exts = _collect_source_extensions(ctx, files, target_name)
    var saw_indet = False
    var indet_res = ConformanceResult.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
    for ei in range(len(exts)):
        var ext_res = _source_info_implies_trait(
            ctx,
            scope,
            exts[ei],
            target_leaf_trait,
            state,
            assumptions,
            visited,
            arg_map,
        )
        if ext_res.is_conforms():
            return Optional(ext_res^)
        if ext_res.is_indeterminate():
            saw_indet = True
            indet_res = ext_res^
    if saw_indet:
        return Optional(indet_res^)
    return None


def _conforms_by_name_impl(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    raw_type: String,
    raw_trait: String,
    state: InferenceState,
    assumptions: List[String],
    mut visited: List[String],
) -> ConformanceResult:
    var t_str = _strip_outer_parens(raw_type)
    var tr_str = _strip_outer_parens(raw_trait)
    if t_str.byte_length() == 0 or tr_str.byte_length() == 0:
        return ConformanceResult.indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM,
            "empty type or trait name",
        )

    # Unwrap `type[...]` produced by formatting `CoreTypeKind.META_TYPE`
    # (e.g., `std.simd.Int`'s `type_id` is `META_TYPE -> ALIAS_REF("Int")`).
    var _tp = _split_generic_head_args(t_str)
    if _tp[0] == "type" and len(_tp[1]) == 1:
        t_str = _strip_outer_parens(_tp[1][0])
    var _trp = _split_generic_head_args(tr_str)
    if _trp[0] == "type" and len(_trp[1]) == 1:
        tr_str = _strip_outer_parens(_trp[1][0])

    # Unwrap `Some[...]` on target trait side.
    if _is_existential_some(tr_str):
        tr_str = _unwrap_existential_some(tr_str)

    # Unwrap source-level trait alias RHS (e.g. `comptime Traits12 = Trait1 & Trait2`).
    # upstream: Mojo/lib/MojoParser/Traits.cpp:doesNominalTypeConformToUncached
    if len(_split_trait_composition(tr_str)) == 1:
        var alias_rhs_opt = _resolve_source_trait_alias_rhs(ctx, scope, tr_str)
        if case .some(alias_rhs) = alias_rhs_opt:
            var avkey = String("tralias::", t_str, "::", tr_str, "->", alias_rhs)
            if not _has_visited(visited, avkey):
                visited.append(avkey)
                var ares = _conforms_by_name_impl(
                    ctx, scope, t_str, alias_rhs, state, assumptions, visited
                )
                _ = visited.pop()
                return ares^

    # Trait composition on target side: `T` conforms to `A & B` iff `T: A` and `T: B`.
    var tr_parts = _split_trait_composition(tr_str)
    if len(tr_parts) > 1:
        var acc = ConformanceResult.conforms()
        for i in range(len(tr_parts)):
            var part_res = _conforms_by_name_impl(
                ctx, scope, t_str, tr_parts[i], state, assumptions, visited
            )
            acc = acc.conjoin(part_res)
        return acc^

    # `AnyType` root accepts every type.
    if _is_any_type_name(tr_str):
        return ConformanceResult.conforms()

    # Exact self-identity.
    if t_str == tr_str:
        return ConformanceResult.conforms()

    # Cycle guard.
    var vkey = String(t_str, "::", tr_str)
    if _has_visited(visited, vkey):
        return ConformanceResult.indeterminate(
            IndeterminateReason.CYCLE,
            String("cyclic conformance check: ", t_str, " : ", tr_str),
        )
    visited.append(vkey)

    # Check scope-level assumptions first (`where conforms_to(T, Trait)` / `not conforms_to(T, Trait)`).
    var tr_leaf = _base_trait_leaf(tr_str)
    for ai in range(len(assumptions)):
        var a = _strip_outer_parens(assumptions[ai])
        if a == String("conforms_to(", t_str, ", ", tr_str, ")") or a == String(
            "conforms_to(", t_str, ", ", tr_leaf, ")"
        ):
            _ = visited.pop()
            return ConformanceResult.conforms()
        if a == String("not conforms_to(", t_str, ", ", tr_str, ")") or a == String(
            "not conforms_to(", t_str, ", ", tr_leaf, ")"
        ):
            _ = visited.pop()
            return ConformanceResult.does_not_conform(
                String("'", t_str, "' violates negated assumption for '", tr_leaf, "'")
            )
        # Support trait-hierarchy upcast from assumed `conforms_to(T, Derived)` to `Base`.
        # Ensure the matching `)` closes the entire assumption (reject trailing `or ...`, `== False`, `!= True`, ternaries).
        if _starts_with(a, "conforms_to("):
            var alp = _find_top_level_char(a, UInt8(ord("(")))
            var arp = _find_top_level_char(a, UInt8(ord(")")))
            if alp == 11 and arp == len(a.as_bytes()) - 1 and arp > alp:
                var abody = _trim(
                    StringSpan(unsafe_from_utf8=a.as_bytes()[alp + 1 : arp])
                )
                var aargs = _split_top_level_char(abody, UInt8(ord(",")))
                if len(aargs) == 2 and _trim(aargs[0]) == t_str:
                    var ap_parts = _split_trait_composition(_trim(aargs[1]))
                    for api in range(len(ap_parts)):
                        var atr = _trim(ap_parts[api])
                        if atr == tr_str or atr == tr_leaf or is_subtrait_by_name(ctx, scope, atr, tr_str):
                            _ = visited.pop()
                            return ConformanceResult.conforms()

    # Existential `Some[TraitExpr]` on subject side (`Traits.cpp:1209-1228`).
    if _is_existential_some(t_str):
        var inner_bound = _unwrap_existential_some(t_str)
        var inner_parts = _split_trait_composition(inner_bound)
        for pi in range(len(inner_parts)):
            if _base_trait_leaf(inner_parts[pi]) == tr_leaf:
                _ = visited.pop()
                return ConformanceResult.conforms()
            if _is_subtrait_by_name_impl(
                ctx, scope, inner_parts[pi], tr_leaf, visited
            ):
                _ = visited.pop()
                return ConformanceResult.conforms()
        _ = visited.pop()
        return ConformanceResult.indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM,
            String(
                "existential '",
                t_str,
                "' is not proven to conform to '",
                tr_leaf,
                "'",
            ),
        )

    # Resolve subject and target decls in scope (falling back to prelude).
    var s_parts = _split_generic_head_args(t_str)
    var s_head = _trim(s_parts[0])
    var s_args = s_parts[1].copy()

    var s_found = _find_decl_info_by_name_in_scope(ctx, scope, s_head)
    var t_found = _find_decl_info_by_name_in_scope(ctx, scope, tr_leaf)

    # Trait composition on subject side (e.g. `A & B` passed as type bound).
    var subj_comp = _split_trait_composition(t_str)
    if len(subj_comp) > 1:
        for pi in range(len(subj_comp)):
            var cr = _conforms_by_name_impl(
                ctx, scope, subj_comp[pi], tr_str, state, assumptions, visited
            )
            if cr.is_conforms():
                _ = visited.pop()
                return cr^
        _ = visited.pop()
        return ConformanceResult.indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM,
            String("composition '", t_str, "' does not entail '", tr_leaf, "'"),
        )

    # Unknown name: could be an unbound symbolic type parameter!
    if not s_found[0]:
        _ = visited.pop()
        return ConformanceResult.indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM,
            String("type '", t_str, "' is an unresolved or symbolic parameter"),
        )

    var s_sym = s_found[0].value().copy()
    var s_info_opt = s_found[1].copy()
    var t_file_id = FileId.INVALID
    if t_found[0]:
        t_file_id = t_found[0].value().file_id

    # Source declaration path.
    if s_info_opt:
        var s_info = s_info_opt.value().copy()
        var arg_map = _bind_generic_args_into_state(
            ctx, s_info.param_names, s_args, state
        )
        var src_res = _source_info_implies_trait(
            ctx, scope, s_info, tr_leaf, state, assumptions, visited, arg_map
        )
        if src_res.is_conforms():
            _ = visited.pop()
            return src_res^

        # Check `__extension` blocks in struct's parent scope and trait's parent scope.
        if not s_info.find_negated(tr_leaf):
            var ext_opt = _check_extensions_for_type(
                ctx,
                scope,
                s_head,
                tr_leaf,
                state,
                assumptions,
                visited,
                arg_map,
                s_info.file_id,
                t_file_id,
            )
            if ext_opt:
                var er = ext_opt.value().copy()
                if er.is_conforms() or src_res.is_does_not_conform():
                    _ = visited.pop()
                    return er^
        _ = visited.pop()
        return src_res^

    # BaseImage declaration path.
    if s_sym.source_kind == SYMBOL_ORIGIN_BASE and ctx.state.base_image:
        var t_sym_opt = t_found[0].copy()
        if Bool(t_sym_opt) and t_sym_opt.value().source_kind == SYMBOL_ORIGIN_BASE:
            var base_res = _check_base_decl_conforms(
                ctx.state.base_image.value(),
                s_sym.base_decl_idx,
                t_sym_opt.value().base_decl_idx,
            )
            if base_res.is_conforms():
                _ = visited.pop()
                return base_res^
            # Allow source `__extension` blocks to extend BaseImage types (e.g. `Int`, `List`).
            var empty_map = Dict[String, String]()
            var ext_opt = _check_extensions_for_type(
                ctx,
                scope,
                s_head,
                tr_leaf,
                state,
                assumptions,
                visited,
                empty_map,
                FileId.INVALID,
                t_file_id,
            )
            if ext_opt and ext_opt.value().is_conforms():
                _ = visited.pop()
                return ext_opt.value().copy()
            _ = visited.pop()
            return base_res^

        # Source-defined trait implemented via `__extension` on a BaseImage type.
        var empty_map = Dict[String, String]()
        var ext_opt = _check_extensions_for_type(
            ctx,
            scope,
            s_head,
            tr_leaf,
            state,
            assumptions,
            visited,
            empty_map,
            FileId.INVALID,
            t_file_id,
        )
        if ext_opt:
            _ = visited.pop()
            return ext_opt.value().copy()
        _ = visited.pop()
        return ConformanceResult.does_not_conform(
            String("'", t_str, "' does not conform to '", tr_leaf, "'")
        )

    _ = visited.pop()
    return ConformanceResult.indeterminate(
        IndeterminateReason.UNRESOLVED_IMPORT,
        String("unable to inspect declaration '", t_str, "'"),
    )


def _is_subtrait_by_name_impl(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    raw_sub: String,
    raw_sup: String,
    mut visited: List[String],
) -> Bool:
    var sub_s = _strip_outer_parens(raw_sub)
    var sup_s = _strip_outer_parens(raw_sup)
    if _is_existential_some(sub_s):
        sub_s = _unwrap_existential_some(sub_s)
    if _is_existential_some(sup_s):
        sup_s = _unwrap_existential_some(sup_s)
    if _is_any_type_name(sup_s):
        return True
    if sub_s == sup_s:
        return True

    # Composition rules.
    var sup_parts = _split_trait_composition(sup_s)
    if len(sup_parts) > 1:
        for i in range(len(sup_parts)):
            if not _is_subtrait_by_name_impl(ctx, scope, sub_s, sup_parts[i], visited):
                return False
        return True

    var sub_parts = _split_trait_composition(sub_s)
    if len(sub_parts) > 1:
        for i in range(len(sub_parts)):
            if _is_subtrait_by_name_impl(ctx, scope, sub_parts[i], sup_s, visited):
                return True
        return False

    var sub_leaf = _base_trait_leaf(sub_s)
    var sup_leaf = _base_trait_leaf(sup_s)
    if sub_leaf == sup_leaf:
        return True

    var vkey = String("sub::", sub_leaf, "->", sup_leaf)
    if _has_visited(visited, vkey):
        return False
    visited.append(vkey)

    # Unwrap source-level trait aliases on either side.
    if case .some(sub_rhs) = _resolve_source_trait_alias_rhs(ctx, scope, sub_s):
        var ok_sub = _is_subtrait_by_name_impl(ctx, scope, sub_rhs, sup_s, visited)
        _ = visited.pop()
        return ok_sub
    if case .some(sup_rhs) = _resolve_source_trait_alias_rhs(ctx, scope, sup_s):
        var ok_sup = _is_subtrait_by_name_impl(ctx, scope, sub_s, sup_rhs, visited)
        _ = visited.pop()
        return ok_sup

    var s_found = _find_decl_info_by_name_in_scope(ctx, scope, sub_leaf)
    var t_found = _find_decl_info_by_name_in_scope(ctx, scope, sup_leaf)

    if s_found[1]:
        var info = s_found[1].value().copy()
        var sub_scope = scope.copy()
        if s_found[0]:
            var s_sym = s_found[0].value().copy()
            if s_sym.file_id.is_valid() and s_sym.file_id != scope.file_id:
                var switched = False
                if case .some(ref sbind) = ctx.state._decl_bindings.find(s_sym.decl_id):
                    if sbind.module_name.byte_length() > 0:
                        var sms = module_scope(ctx, sbind.module_name)
                        if sms.is_known():
                            sub_scope = sms.value.value().copy()
                            switched = True
                    if not switched:
                        sub_scope = ModuleScope(
                            ScopeKind.SOURCE_MODULE,
                            name=sbind.module_name,
                            file_id=s_sym.file_id,
                            has_prelude_fallback=True,
                        )
                        switched = True
                if not switched and s_sym.target_module.byte_length() > 0:
                    var sms2 = module_scope(ctx, s_sym.target_module)
                    if sms2.is_known():
                        sub_scope = sms2.value.value().copy()
                        switched = True
                if not switched:
                    sub_scope = ModuleScope(
                        ScopeKind.SOURCE_MODULE,
                        name=String(""),
                        file_id=s_sym.file_id,
                        has_prelude_fallback=True,
                    )
        for i in range(len(info.conformances)):
            var p = _base_trait_leaf(info.conformances[i].trait_name)
            if p == sup_leaf:
                _ = visited.pop()
                return True
            if _is_subtrait_by_name_impl(ctx, sub_scope, p, sup_leaf, visited):
                _ = visited.pop()
                return True
        _ = visited.pop()
        return False

    if (
        Bool(s_found[0])
        and Bool(t_found[0])
        and s_found[0].value().source_kind == SYMBOL_ORIGIN_BASE
        and t_found[0].value().source_kind == SYMBOL_ORIGIN_BASE
        and Bool(ctx.state.base_image)
    ):
        var ok = _base_decl_is_subtrait(
            ctx.state.base_image.value(),
            s_found[0].value().base_decl_idx,
            t_found[0].value().base_decl_idx,
        )
        _ = visited.pop()
        return ok

    _ = visited.pop()
    return False


def _extract_source_alias_rhs_and_params(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    raw_name: String,
) -> Tuple[Bool, String, String]:
    """Resolve a source `comptime` / `alias` declaration to `(found, params_raw, rhs_raw)`."""
    var parts = _split_generic_head_args(raw_name)
    var head = _trim(parts[0])
    if head.byte_length() == 0:
        return (False, String(""), String(""))
    var res = resolve_path(ctx, scope, head)
    if not res.is_known():
        return (False, String(""), String(""))
    var syms = res.value.value().copy()
    if len(syms) == 0:
        return (False, String(""), String(""))
    var sym = syms[0].copy()
    var bind_opt = ctx.state._decl_bindings.find(sym.decl_id)
    if not bind_opt:
        return (False, String(""), String(""))
    var bind = bind_opt.value().copy()
    if bind.source_kind != SYMBOL_ORIGIN_SOURCE or not bind.file_id.is_valid():
        return (False, String(""), String(""))
    var it_res = load_module_item_tree(ctx, bind.file_id)
    if not it_res.is_known():
        return (False, String(""), String(""))
    var it = it_res.value.value().copy()
    var idx = Int(bind.item_idx)
    if idx < 0 or idx >= len(it.items):
        return (False, String(""), String(""))
    var ik = it.items[idx].kind
    if ik != ItemKind.ALIAS and ik != ItemKind.COMPTIME:
        return (False, String(""), String(""))
    var gt_opt = ctx.state._green_trees.find(bind.file_id)
    if not gt_opt:
        return (False, String(""), String(""))
    var hdr = _find_child(gt_opt.value().arena[], it.items[idx].node_handle, SyntaxKind.HEADER)
    if not hdr.is_valid():
        return (False, String(""), String(""))
    var htxt = _trim(_node_text(gt_opt.value().arena[], hdr))
    if _ends_with(htxt, ":"):
        var _ht = _trim(StringSpan(unsafe_from_utf8=htxt.as_bytes()[: len(htxt.as_bytes()) - 1]))
        htxt = _ht^
    var eq_pos = _find_top_level_char(htxt, UInt8(ord("=")))
    if eq_pos < 0:
        return (False, String(""), String(""))
    var lhs = _trim(StringSpan(unsafe_from_utf8=htxt.as_bytes()[:eq_pos]))
    var rhs = _trim(StringSpan(unsafe_from_utf8=htxt.as_bytes()[eq_pos + 1 :]))
    var params_raw = String("")
    var lb = _find_top_level_char(lhs, UInt8(ord("[")))
    if lb >= 0:
        var rb = _find_top_level_char(lhs, UInt8(ord("]")))
        if rb > lb:
            params_raw = _trim(StringSpan(unsafe_from_utf8=lhs.as_bytes()[lb + 1 : rb]))
    return (True, params_raw^, rhs^)


def _resolve_source_trait_alias_rhs(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    raw_name: String,
) -> Optional[String]:
    """Unwrap a source trait alias (including `A & B` compositions and parametric aliases)."""
    var parts = _split_generic_head_args(raw_name)
    var head = _trim(parts[0])
    var args = parts[1].copy()
    var ex = _extract_source_alias_rhs_and_params(ctx, scope, head)
    if not ex[0] or ex[2].byte_length() == 0:
        return None
    var params_raw = ex[1]
    var rhs = ex[2]
    # Unbound parametric alias without `[...]` is NOT a concrete trait expression.
    if params_raw.byte_length() > 0 and len(args) == 0:
        return None
    if params_raw.byte_length() > 0 and len(args) > 0:
        var pnames_info = ParsedNominalInfo(head)
        _apply_param_names_from_bracket_list(String("[", params_raw, "]"), pnames_info)
        var pmap = Dict[String, String]()
        var n = min(len(pnames_info.param_names), len(args))
        for i in range(n):
            pmap[pnames_info.param_names[i]] = args[i]
        rhs = _rewrite_condition_with_map(rhs, pmap)
    return Optional(rhs^)


def resolve_source_trait_alias_info(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    raw_name: String,
) -> Tuple[Bool, String, String]:
    """Public helper returning `(is_source_alias, params_raw, rhs_raw)` for diagnostics/`aka` notes."""
    return _extract_source_alias_rhs_and_params(ctx, scope, raw_name)


# ===-----------------------------------------------------------------------===#
# Public Conformance & Subtrait API
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/Traits.cpp:doesNominalTypeConformToCached
def conforms(
    mut ctx: ResolverContext, type_id: TypeId, trait_id: TypeId
) -> ConformanceResult:
    """Check whether `FrozenBaseImage` `type_id` conforms to `trait_id`, memoized via `query_db`."""
    if not type_id.is_valid() or not trait_id.is_valid():
        return ConformanceResult.indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT,
            "invalid TypeId in conformance query",
        )
    if type_id == trait_id:
        return ConformanceResult.conforms()

    var qk = _conforms_type_key(type_id, trait_id)
    var cstat = ctx.db.check_memo(qk)
    if cstat == CacheStatus.hit:
        if case .some(h) = ctx.db.get_memo_handle(qk):
            return _decode_conformance_payload(h.arc.get().tag, h.to_string())

    var begin_r = ctx.db.begin_query(qk)
    if begin_r != IndeterminateReason.NONE:
        return ConformanceResult.indeterminate(begin_r)

    var res: ConformanceResult
    if not ctx.state.base_image:
        res = ConformanceResult.indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT,
            "no FrozenBaseImage loaded for TypeId conformance query",
        )
    else:
        var img = ctx.state.base_image.value()
        ctx.db.record_dep(_base_image_input_key(), QueryDurability.HIGH)
        var d0 = 0
        var d1 = 0
        var s_pair = _resolve_base_type_to_decl(img, type_id.raw, d0)
        var t_pair = _resolve_base_type_to_decl(img, trait_id.raw, d1)
        if _is_any_type_name(t_pair[1]):
            res = ConformanceResult.conforms()
        else:
            res = _check_base_decl_conforms(img, s_pair[0], t_pair[0])

    if res.is_definite():
        _ = ctx.db.end_query(qk, _encode_conformance_payload(res))
    else:
        ctx.db.abort_query()
    return res^


# upstream: Mojo/lib/MojoParser/Traits.cpp:doesNominalTypeConformToCached
def conforms(
    mut ctx: ResolverContext, type_decl: DeclId, trait_decl: DeclId
) -> ConformanceResult:
    """Check whether `type_decl` conforms to `trait_decl`, memoized via `query_db`."""
    if not type_decl.is_valid() or not trait_decl.is_valid():
        return ConformanceResult.indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT,
            "invalid DeclId in conformance query",
        )
    if type_decl == trait_decl:
        return ConformanceResult.conforms()

    var qk = _conforms_decl_key(type_decl, trait_decl)
    var cstat = ctx.db.check_memo(qk)
    if cstat == CacheStatus.hit:
        if case .some(h) = ctx.db.get_memo_handle(qk):
            return _decode_conformance_payload(h.arc.get().tag, h.to_string())

    var begin_r = ctx.db.begin_query(qk)
    if begin_r != IndeterminateReason.NONE:
        return ConformanceResult.indeterminate(begin_r)

    var res = ConformanceResult.indeterminate(
        IndeterminateReason.UNRESOLVED_IMPORT,
        "declaration not found in ResolverContext",
    )

    var s_bind_opt = ctx.state._decl_bindings.find(type_decl)
    var t_bind_opt = ctx.state._decl_bindings.find(trait_decl)
    if Bool(s_bind_opt) and Bool(t_bind_opt):
        var s_bind = s_bind_opt.value().copy()
        var t_bind = t_bind_opt.value().copy()
        if s_bind.source_kind == SYMBOL_ORIGIN_BASE:
            ctx.db.record_dep(_base_image_input_key(), QueryDurability.HIGH)
        elif s_bind.file_id.is_valid():
            ctx.db.record_dep(_file_input_key(s_bind.file_id), QueryDurability.LOW)
        if t_bind.source_kind == SYMBOL_ORIGIN_BASE:
            ctx.db.record_dep(_base_image_input_key(), QueryDurability.HIGH)
        elif t_bind.file_id.is_valid():
            ctx.db.record_dep(_file_input_key(t_bind.file_id), QueryDurability.LOW)

        if (
            s_bind.source_kind == SYMBOL_ORIGIN_BASE
            and t_bind.source_kind == SYMBOL_ORIGIN_BASE
            and ctx.state.base_image
        ):
            res = _check_base_decl_conforms(
                ctx.state.base_image.value(),
                s_bind.base_decl_idx,
                t_bind.base_decl_idx,
            )
        else:
            var scope = ModuleScope(
                ScopeKind.SOURCE_MODULE,
                name=s_bind.module_name,
                file_id=s_bind.file_id,
                has_prelude_fallback=True,
            )
            if s_bind.module_name.byte_length() > 0:
                var ms = module_scope(ctx, s_bind.module_name)
                if ms.is_known():
                    scope = ms.value.value().copy()
            var s_name = ctx.state.sym_interner.resolve(s_bind.name_sym)
            var t_name = ctx.state.sym_interner.resolve(t_bind.name_sym)
            var empty_state = InferenceState()
            var empty_assumptions = List[String]()
            var visited = List[String]()
            res = _conforms_by_name_impl(
                ctx, scope, s_name, t_name, empty_state, empty_assumptions, visited
            )

    if res.is_definite():
        _ = ctx.db.end_query(qk, _encode_conformance_payload(res))
    else:
        ctx.db.abort_query()
    return res^


# upstream: Mojo/lib/MojoParser/Traits.cpp:doesNominalTypeConformToUncached
def conforms_by_name(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    type_name: String,
    trait_name: String,
    state: InferenceState,
    assumptions: List[String] = List[String](),
) -> ConformanceResult:
    """Check conformance by Mojo surface type/trait spelling (supports `A & B`, `Some[T]`, `Box[Int]`)."""
    var use_cache = len(assumptions) == 0 and _state_is_empty(state)
    var qk = _conforms_name_key(type_name, trait_name)
    if use_cache:
        var cstat = ctx.db.check_memo(qk)
        if cstat == CacheStatus.hit:
            if case .some(h) = ctx.db.get_memo_handle(qk):
                return _decode_conformance_payload(h.arc.get().tag, h.to_string())
        var begin_r = ctx.db.begin_query(qk)
        if begin_r != IndeterminateReason.NONE:
            return ConformanceResult.indeterminate(begin_r)
        if scope.file_id.is_valid():
            ctx.db.record_dep(_file_input_key(scope.file_id), QueryDurability.LOW)
        elif ctx.state.base_image:
            ctx.db.record_dep(_base_image_input_key(), QueryDurability.HIGH)

    var visited = List[String]()
    var res = _conforms_by_name_impl(
        ctx, scope, type_name, trait_name, state, assumptions, visited
    )

    if use_cache:
        if res.is_definite():
            _ = ctx.db.end_query(qk, _encode_conformance_payload(res))
        else:
            ctx.db.abort_query()
    return res^


# upstream: Mojo/lib/MojoParser/Traits.cpp:doesNominalTypeConformToUncached
def conforms_in_store(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    types: CoreTypeStore,
    exprs: ParamExprStore,
    strings: StringInterner,
    state: InferenceState,
    type_id: TypeId,
    trait_id: TypeId,
    assumptions: List[String] = List[String](),
) -> ConformanceResult:
    """Check conformance for types interned in a local `CoreTypeStore` (used by `sema_overload`/`sema_expr`)."""
    if types.is_error(type_id) or types.is_error(trait_id):
        return ConformanceResult.indeterminate(
            IndeterminateReason.UPSTREAM_ERROR,
            "error type in conformance check",
        )
    var type_name = types.format_type(type_id, strings)
    var trait_name = types.format_type(trait_id, strings)
    _ = exprs
    return conforms_by_name(ctx, scope, type_name, trait_name, state, assumptions)


# upstream: Mojo/lib/MojoParser/Traits.cpp:isSubtrait
def is_subtrait(
    mut ctx: ResolverContext, sub_trait: DeclId, super_trait: DeclId
) -> Bool:
    """Return `True` if `sub_trait` equals or transitively refines `super_trait`."""
    if not sub_trait.is_valid() or not super_trait.is_valid():
        return False
    if sub_trait == super_trait:
        return True

    var qk = _is_subtrait_decl_key(sub_trait, super_trait)
    var cstat = ctx.db.check_memo(qk)
    if cstat == CacheStatus.hit:
        if case .some(h) = ctx.db.get_memo_handle(qk):
            return h.arc.get().tag == _PAYLOAD_CONFORMS

    var begin_r = ctx.db.begin_query(qk)
    if begin_r != IndeterminateReason.NONE:
        return False

    var result = False
    var s_opt = ctx.state._decl_bindings.find(sub_trait)
    var t_opt = ctx.state._decl_bindings.find(super_trait)
    if Bool(s_opt) and Bool(t_opt):
        var s_bind = s_opt.value().copy()
        var t_bind = t_opt.value().copy()
        if s_bind.source_kind == SYMBOL_ORIGIN_BASE:
            ctx.db.record_dep(_base_image_input_key(), QueryDurability.HIGH)
        elif s_bind.file_id.is_valid():
            ctx.db.record_dep(_file_input_key(s_bind.file_id), QueryDurability.LOW)

        if (
            s_bind.source_kind == SYMBOL_ORIGIN_BASE
            and t_bind.source_kind == SYMBOL_ORIGIN_BASE
            and ctx.state.base_image
        ):
            result = _base_decl_is_subtrait(
                ctx.state.base_image.value(),
                s_bind.base_decl_idx,
                t_bind.base_decl_idx,
            )
        else:
            var scope = ModuleScope(
                ScopeKind.SOURCE_MODULE,
                name=s_bind.module_name,
                file_id=s_bind.file_id,
                has_prelude_fallback=True,
            )
            if s_bind.module_name.byte_length() > 0:
                var ms = module_scope(ctx, s_bind.module_name)
                if ms.is_known():
                    scope = ms.value.value().copy()
            var visited = List[String]()
            result = _is_subtrait_by_name_impl(
                ctx,
                scope,
                ctx.state.sym_interner.resolve(s_bind.name_sym),
                ctx.state.sym_interner.resolve(t_bind.name_sym),
                visited,
            )

    _ = ctx.db.end_query(
        qk,
        QueryPayload.empty(
            tag=_PAYLOAD_CONFORMS if result else _PAYLOAD_DOES_NOT_CONFORM
        ),
    )
    return result


# upstream: Mojo/lib/MojoParser/Traits.cpp:isSubtrait
def is_subtrait(
    mut ctx: ResolverContext, sub_trait: TypeId, super_trait: TypeId
) -> Bool:
    """Return `True` if `FrozenBaseImage` trait `sub_trait` refines `super_trait`."""
    if not sub_trait.is_valid() or not super_trait.is_valid():
        return False
    if sub_trait == super_trait:
        return True
    if not ctx.state.base_image:
        return False
    var img = ctx.state.base_image.value()
    var d0 = 0
    var d1 = 0
    var s_pair = _resolve_base_type_to_decl(img, sub_trait.raw, d0)
    var t_pair = _resolve_base_type_to_decl(img, super_trait.raw, d1)
    if _is_any_type_name(t_pair[1]):
        return True
    return _base_decl_is_subtrait(img, s_pair[0], t_pair[0])


def is_subtrait_by_name(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    sub_name: String,
    super_name: String,
) -> Bool:
    """Return `True` if trait expression `sub_name` refines or entails `super_name`."""
    var visited = List[String]()
    return _is_subtrait_by_name_impl(ctx, scope, sub_name, super_name, visited)


def _is_non_trait_literal_text(s: String) -> Bool:
    if s == "True" or s == "False" or s == "None":
        return True
    var bs = s.as_bytes()
    if len(bs) == 0:
        return False
    var b0 = bs[0]
    return (
        (b0 >= UInt8(ord("0")) and b0 <= UInt8(ord("9")))
        or b0 == UInt8(ord("'"))
        or b0 == UInt8(ord('"'))
        or b0 == UInt8(ord("-"))
    )


def _is_trait_name_in_scope_impl(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    raw_name: String,
    mut visited: List[String],
) -> Int:
    var s = _strip_outer_parens(raw_name)
    if _is_existential_some(s):
        s = _unwrap_existential_some(s)
    if _is_any_type_name(s):
        return 1
    if _is_non_trait_literal_text(s):
        return 2
    var parts = _split_trait_composition(s)
    if len(parts) > 1:
        var saw_trait = False
        var all_non_trait = True
        for i in range(len(parts)):
            var r = _is_trait_name_in_scope_impl(ctx, scope, parts[i], visited)
            if r == 1:
                saw_trait = True
                all_non_trait = False
            elif r == 0:
                all_non_trait = False
        if saw_trait:
            return 1
        if all_non_trait:
            return 2
        return 0
    var head_parts = _split_generic_head_args(s)
    var head = _strip_outer_parens(head_parts[0])
    var scope_key = (
        scope.name
        if scope.name.byte_length() > 0
        else String("fid:", String(scope.file_id.raw))
    )
    var rp_opt: Optional[List[ResolvedSymbol]] = None
    if "." in head:
        var full_rp = resolve_path(ctx, scope, head)
        if full_rp.is_known():
            var full_syms = full_rp.value.value().copy()
            if len(full_syms) > 0:
                rp_opt = Optional(full_syms^)
        if not rp_opt:
            var hb = head.as_bytes()
            var last_dot = -1
            for i in range(len(hb)):
                if hb[i] == UInt8(ord(".")):
                    last_dot = i
            if last_dot > 0:
                var qualifier = String(StringSpan(unsafe_from_utf8=hb[0:last_dot]))
                var q_rp = resolve_path(ctx, scope, qualifier)
                if q_rp.is_known():
                    var q_syms = q_rp.value.value().copy()
                    if len(q_syms) > 0:
                        var qdk = q_syms[0].decl_kind
                        if (
                            qdk == CoreDeclKind.STRUCT.code
                            or qdk == CoreDeclKind.ENUM.code
                            or qdk == CoreDeclKind.UNION.code
                        ):
                            return 2
    var leaf = _base_trait_leaf(s)
    if leaf.byte_length() == 0:
        return 0
    if _is_non_trait_literal_text(leaf):
        return 2
    var vkey = String(scope_key, ":", head if rp_opt else leaf)
    if vkey in visited:
        return 0
    var syms: List[ResolvedSymbol]
    if rp_opt:
        syms = rp_opt.value().copy()
    else:
        var rp = resolve_path(ctx, scope, leaf)
        if not rp.is_known():
            return 0
        syms = rp.value.value().copy()
    if len(syms) == 0:
        return 0
    var sym = syms[0].copy()
    var dk = sym.decl_kind
    if dk == CoreDeclKind.TRAIT.code:
        return 1
    if (
        dk == CoreDeclKind.STRUCT.code
        or dk == CoreDeclKind.ENUM.code
        or dk == CoreDeclKind.UNION.code
        or dk == CoreDeclKind.FN.code
        or dk == CoreDeclKind.GLOBAL.code
    ):
        return 2
    if dk == CoreDeclKind.ALIAS.code:
        if sym.source_kind == SYMBOL_ORIGIN_BASE and ctx.state.base_image:
            var img = ctx.state.base_image.value()
            var un = _resolve_base_decl_idx_unwrap_alias(img, sym.base_decl_idx)
            if un[0] != INVALID_RAW_ID:
                if case .some(ud) = img.decl_record(un[0]):
                    if ud.kind == CoreDeclKind.TRAIT.code:
                        return 1
                    if (
                        ud.kind == CoreDeclKind.STRUCT.code
                        or ud.kind == CoreDeclKind.ENUM.code
                        or ud.kind == CoreDeclKind.UNION.code
                        or ud.kind == CoreDeclKind.FN.code
                        or ud.kind == CoreDeclKind.GLOBAL.code
                    ):
                        return 2
            return 0
        var ex = _extract_source_alias_rhs_and_params(ctx, scope, leaf)
        if ex[0] and ex[1].byte_length() == 0 and ex[2].byte_length() > 0:
            var alias_scope = scope.copy()
            if sym.file_id.is_valid() and sym.file_id != scope.file_id:
                var switched = False
                if case .some(ref abind) = ctx.state._decl_bindings.find(sym.decl_id):
                    if abind.module_name.byte_length() > 0:
                        var ams = module_scope(ctx, abind.module_name)
                        if ams.is_known():
                            alias_scope = ams.value.value().copy()
                            switched = True
                    if not switched:
                        alias_scope = ModuleScope(
                            ScopeKind.SOURCE_MODULE,
                            name=abind.module_name,
                            file_id=sym.file_id,
                            has_prelude_fallback=True,
                        )
                        switched = True
                if not switched and sym.target_module.byte_length() > 0:
                    var ams2 = module_scope(ctx, sym.target_module)
                    if ams2.is_known():
                        alias_scope = ams2.value.value().copy()
                        switched = True
                if not switched:
                    alias_scope = ModuleScope(
                        ScopeKind.SOURCE_MODULE,
                        name=String(""),
                        file_id=sym.file_id,
                        has_prelude_fallback=True,
                    )
            visited.append(vkey)
            var res = _is_trait_name_in_scope_impl(ctx, alias_scope, ex[2], visited)
            _ = visited.pop()
            return res
    return 0


# upstream: Mojo/lib/MojoParser/Traits.cpp
def is_trait_name_in_scope(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    raw_name: String,
) -> Int:
    """Classify whether `raw_name` resolves to a trait (`1`), non-trait decl (`2`), or unknown (`0`)."""
    var visited = List[String]()
    return _is_trait_name_in_scope_impl(ctx, scope, raw_name, visited)


# ===-----------------------------------------------------------------------===#
# Trait composition canonicalization / reduction / merging
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/Traits.cpp:canonicalizeTraitCompositionSymbols
def canonicalize_trait_composition(traits: List[String]) -> List[String]:
    """Deduplicate and deterministically sort trait composition symbols."""
    var out = List[String]()
    for i in range(len(traits)):
        var s = _strip_outer_parens(traits[i])
        if s.byte_length() == 0:
            continue
        var parts = _split_trait_composition(s)
        for j in range(len(parts)):
            _append_unique(out, _trim(parts[j]))
    # Insertion sort for deterministic canonical order.
    for i in range(1, len(out)):
        var key = out[i]
        var j = i - 1
        while j >= 0 and out[j] > key:
            out[j + 1] = out[j]
            j -= 1
        out[j + 1] = key
    return out^


# upstream: Mojo/lib/MojoParser/Traits.cpp:reduceTraitCompositionSymbols
def reduce_trait_composition(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    traits: List[String],
) -> List[String]:
    """Drop ancestor traits already implied by another member (e.g. `Movable & AnyType -> Movable`)."""
    var canon = canonicalize_trait_composition(traits)
    var out = List[String]()
    for i in range(len(canon)):
        var implied = False
        for j in range(len(canon)):
            if i == j:
                continue
            if is_subtrait_by_name(ctx, scope, canon[j], canon[i]):
                implied = True
                break
        if not implied:
            out.append(canon[i])
    return out^


# upstream: Mojo/lib/MojoParser/Traits.cpp:mergeTwoMetaTypeBounds
def merge_meta_type_bounds(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    bounds_a: List[String],
    bounds_b: List[String],
) -> List[String]:
    """Compute the common (intersection) trait bound satisfied by both inputs."""
    var ca = canonicalize_trait_composition(bounds_a)
    var cb = canonicalize_trait_composition(bounds_b)
    var common = List[String]()
    for i in range(len(ca)):
        for j in range(len(cb)):
            if ca[i] == cb[j]:
                _append_unique(common, ca[i])
            elif is_subtrait_by_name(ctx, scope, ca[i], cb[j]):
                _append_unique(common, cb[j])
            elif is_subtrait_by_name(ctx, scope, cb[j], ca[i]):
                _append_unique(common, ca[i])
    return reduce_trait_composition(ctx, scope, common)


# ===-----------------------------------------------------------------------===#
# Associated types / aliases & requirement verification
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/Traits.cpp:checkConformanceMember (checkAlias)
def resolve_associated_type(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    type_name: String,
    alias_name: String,
) -> Optional[String]:
    """Resolve `type_name.alias_name` from struct alias definitions or inherited trait defaults."""
    var s_head = _split_generic_head_args(type_name)[0]
    var found = _find_decl_info_by_name_in_scope(ctx, scope, s_head)
    if not found[1]:
        return None
    var info = found[1].value().copy()
    if case .some(val) = info.alias_values.find(alias_name):
        return Optional(val)
    # Search parent traits for defaulted associated aliases.
    for i in range(len(info.conformances)):
        var p_name = _split_generic_head_args(info.conformances[i].trait_name)[0]
        var pf = _find_decl_info_by_name_in_scope(ctx, scope, p_name)
        if pf[1]:
            if case .some(dv) = pf[1].value().alias_values.find(alias_name):
                return Optional(dv)
    return None


def _collect_trait_alias_requirements(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    trait_name: String,
    mut required: List[String],
    mut defaults: List[String],
    mut visited: List[String],
):
    var leaf = _base_trait_leaf(trait_name)
    if _has_visited(visited, leaf):
        return
    visited.append(leaf)
    var found = _find_decl_info_by_name_in_scope(ctx, scope, leaf)
    if not found[1]:
        return
    var info = found[1].value().copy()
    for i in range(len(info.conformances)):
        _collect_trait_alias_requirements(
            ctx, scope, info.conformances[i].trait_name, required, defaults, visited
        )
    for i in range(len(info.aliases)):
        var aname = info.aliases[i]
        if info.has_default_alias(aname):
            _append_unique(defaults, aname)
        else:
            _append_unique(required, aname)


# upstream: Mojo/lib/MojoParser/Traits.cpp:noteMemberNotSpecified
# upstream: Mojo/lib/MojoParser/Traits.cpp:verifyConformanceMember
def check_associated_type_requirements(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    type_name: String,
    trait_name: String,
) -> ConformanceResult:
    """Verify a conforming type provides every non-defaulted associated type/alias of `trait_name`."""
    var s_head = _split_generic_head_args(type_name)[0]
    var s_found = _find_decl_info_by_name_in_scope(ctx, scope, s_head)
    if not s_found[1]:
        return ConformanceResult.indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM,
            String("cannot inspect associated types for '", type_name, "'"),
        )
    var s_info = s_found[1].value().copy()
    var required = List[String]()
    var defaults = List[String]()
    var visited = List[String]()
    _collect_trait_alias_requirements(
        ctx, scope, trait_name, required, defaults, visited
    )
    var missing = List[String]()
    for i in range(len(required)):
        var req = required[i]
        if not s_info.has_alias(req) and not _str_in_list(defaults, req):
            missing.append(String("required member '", req, "' is not specified"))
    if len(missing) > 0:
        return ConformanceResult.does_not_conform_with_notes(
            String(
                s_info.name,
                " does not implement all requirements for ",
                _base_trait_leaf(trait_name),
            ),
            missing^,
        )
    return ConformanceResult.conforms()


# ===-----------------------------------------------------------------------===#
# Deinitability resolution for linear types & synthesized `__deinit__` checks
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct DeinitabilityKind(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Classified deinitability state of a type or trait composition.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:621-745
    # upstream: Mojo/lib/LITDialect/LITOps.cpp:1243-1298
    """

    var code: UInt8

    comptime TRIVIAL_OR_IMPLICIT = Self(0)
    comptime CONDITIONAL_DEINITABLE = Self(1)
    comptime LINEAR_UNCONDITIONAL = Self(2)
    comptime LINEAR_CONDITIONAL = Self(3)
    comptime LINEAR_TRAIT = Self(4)
    comptime INDETERMINATE = Self(5)

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.code == other.code

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.code != other.code

    def __hash__[H: Hasher](self, mut hasher: H):
        self.code.__hash__(hasher)

    @always_inline
    def is_linear(self) -> Bool:
        return self.code == 2 or self.code == 3 or self.code == 4

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "TRIVIAL_OR_IMPLICIT"
        if self.code == 1:
            return "CONDITIONAL_DEINITABLE"
        if self.code == 2:
            return "LINEAR_UNCONDITIONAL"
        if self.code == 3:
            return "LINEAR_CONDITIONAL"
        if self.code == 4:
            return "LINEAR_TRAIT"
        return "INDETERMINATE"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


struct DeinitabilityInfo(Copyable, Movable):
    """Resolved deinitability classification plus custom message metadata."""

    var kind: DeinitabilityKind
    var type_name: String
    var has_custom_message: Bool
    var custom_message: String
    var is_conditional: Bool
    var is_trait: Bool

    def __init__(
        out self,
        kind: DeinitabilityKind = DeinitabilityKind.INDETERMINATE,
        type_name: String = "",
        has_custom_message: Bool = False,
        custom_message: String = "",
        is_conditional: Bool = False,
        is_trait: Bool = False,
    ):
        self.kind = kind
        self.type_name = type_name
        self.has_custom_message = has_custom_message
        self.custom_message = custom_message
        self.is_conditional = is_conditional
        self.is_trait = is_trait

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.type_name = copy.type_name
        self.has_custom_message = copy.has_custom_message
        self.custom_message = copy.custom_message
        self.is_conditional = copy.is_conditional
        self.is_trait = copy.is_trait


def _sort_trait_names_lex(mut names: List[String]):
    var n = len(names)
    for i in range(n):
        for j in range(i + 1, n):
            if names[j] < names[i]:
                var tmp = names[i]
                names[i] = names[j]
                names[j] = tmp^


def _trait_refines_deinitable(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    trait_name: String,
) -> Optional[Bool]:
    var leaf = _base_trait_leaf(trait_name)
    if leaf == "Deinitable":
        return Optional(True)
    if leaf == "AnyType":
        return Optional(False)
    var found = _find_decl_info_by_name_in_scope(ctx, scope, leaf)
    if not found[0]:
        return None
    var sym = found[0].value().copy()
    if found[1]:
        var info = found[1].value().copy()
        if info.kind != CoreDeclKind.TRAIT:
            return None
        var visited = List[String]()
        for i in range(len(info.conformances)):
            var p_leaf = _base_trait_leaf(info.conformances[i].trait_name)
            if p_leaf == "Deinitable":
                return Optional(True)
            if _is_subtrait_by_name_impl(
                ctx, scope, info.conformances[i].trait_name, String("Deinitable"), visited
            ):
                return Optional(True)
        return Optional(False)
    if sym.source_kind == SYMBOL_ORIGIN_BASE and ctx.state.base_image:
        var d_found = _find_decl_info_by_name_in_scope(
            ctx, scope, String("Deinitable")
        )
        ref img = ctx.state.base_image.value()
        var s_rec_opt = img.decl_record(sym.base_decl_idx)
        if not s_rec_opt or s_rec_opt.value().kind != CoreDeclKind.TRAIT.code:
            return None
        if d_found[0] and d_found[0].value().source_kind == SYMBOL_ORIGIN_BASE:
            var d_idx = d_found[0].value().base_decl_idx
            if sym.base_decl_idx == d_idx or _base_decl_is_subtrait(
                img, sym.base_decl_idx, d_idx
            ):
                return Optional(True)
            return Optional(False)
    return None


def _resolve_trait_composition_deinitability(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    comp_parts: List[String],
) -> DeinitabilityInfo:
    """Resolve `DeinitabilityInfo` for one or more trait bounds (`T: A & B`).

    Upstream sorts canonical trait symbols lexicographically and iterates in
    reverse, overwriting `message` for each trait carrying a linear error msg;
    thus the lexicographically earliest trait symbol wins.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:627-649
    # upstream: Mojo/lib/LITDialect/LITUtils.cpp:908-920
    # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:5550-5556
    """
    var leaves = List[String]()
    for i in range(len(comp_parts)):
        var lf = _base_trait_leaf(comp_parts[i])
        if lf.byte_length() > 0:
            _append_unique(leaves, lf)
    if len(leaves) == 0:
        return DeinitabilityInfo(DeinitabilityKind.INDETERMINATE)
    _sort_trait_names_lex(leaves)

    # Iterate in reverse lexicographic order so the earliest symbol wins,
    # matching `llvm::reverse(refinedTrait.getSymbols())`.
    var winner_has_custom = False
    var winner_msg = String("")
    var winner_name = leaves[0]
    for i in range(len(leaves) - 1, -1, -1):
        var lf = leaves[i]
        var ref_opt = _trait_refines_deinitable(ctx, scope, lf)
        if not ref_opt:
            return DeinitabilityInfo(DeinitabilityKind.INDETERMINATE, lf)
        if ref_opt.value():
            return DeinitabilityInfo(
                DeinitabilityKind.TRIVIAL_OR_IMPLICIT, lf, is_trait=True
            )
        var found = _find_decl_info_by_name_in_scope(ctx, scope, lf)
        if found[1]:
            var tinfo = found[1].value().copy()
            if tinfo.is_explicit_destroy and tinfo.has_explicit_destroy_reason:
                winner_has_custom = True
                winner_msg = tinfo.explicit_destroy_reason
                winner_name = lf
            else:
                winner_has_custom = False
                winner_msg = String("")
                winner_name = lf
        else:
            winner_has_custom = False
            winner_msg = String("")
            winner_name = lf
    return DeinitabilityInfo(
        DeinitabilityKind.LINEAR_TRAIT,
        winner_name,
        winner_has_custom,
        winner_msg,
        False,
        True,
    )


# upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:621-745
# upstream: Mojo/lib/LITDialect/LITOps.cpp:1243-1298
def resolve_deinitability(
    mut ctx: ResolverContext,
    scope: ModuleScope,
    type_name: String,
    state: InferenceState = InferenceState(),
    assumptions: List[String] = List[String](),
) -> DeinitabilityInfo:
    """Classify whether `type_name` is Deinitable, conditionally Deinitable, or linear."""
    var t_str = _trim(_strip_outer_parens(type_name))
    if t_str.byte_length() == 0:
        return DeinitabilityInfo(DeinitabilityKind.INDETERMINATE)

    var comp_parts = _split_trait_composition(t_str)
    if len(comp_parts) > 1:
        return _resolve_trait_composition_deinitability(ctx, scope, comp_parts)

    var s_parts = _split_generic_head_args(t_str)
    var s_head = _base_trait_leaf(_trim(s_parts[0]))
    var s_args = s_parts[1].copy()
    if s_head.byte_length() == 0:
        return DeinitabilityInfo(DeinitabilityKind.INDETERMINATE)

    var found = _find_decl_info_by_name_in_scope(ctx, scope, s_head)
    if not found[0]:
        return DeinitabilityInfo(DeinitabilityKind.INDETERMINATE, s_head)
    var sym = found[0].value().copy()

    # Source declaration (struct, enum, union, or trait).
    if found[1]:
        var info = found[1].value().copy()
        if info.kind == CoreDeclKind.TRAIT:
            var single = List[String]()
            single.append(s_head)
            return _resolve_trait_composition_deinitability(ctx, scope, single)

        if case .some(neg) = info.find_negated("Deinitable"):
            var has_custom_neg = (
                neg.has_else_message or info.has_explicit_destroy_reason
            )
            var custom_neg_msg = (
                neg.else_message
                if neg.has_else_message
                else info.explicit_destroy_reason
            )
            return DeinitabilityInfo(
                DeinitabilityKind.LINEAR_UNCONDITIONAL,
                s_head,
                has_custom_neg,
                custom_neg_msg,
                False,
                False,
            )

        var header_assumptions = List[String]()
        for hwi in range(len(info.header_where_clauses)):
            var hparts = _split_top_level_and(info.header_where_clauses[hwi])
            for pi in range(len(hparts)):
                _append_unique(header_assumptions, hparts[pi])

        var found_deinit_entry = False
        var deinit_entry = ParsedConformanceEntry("Deinitable")
        for i in range(len(info.conformances)):
            if _base_trait_leaf(info.conformances[i].trait_name) == "Deinitable":
                found_deinit_entry = True
                deinit_entry = info.conformances[i].copy()
                break

        if not found_deinit_entry:
            if info.is_explicit_destroy:
                return DeinitabilityInfo(
                    DeinitabilityKind.LINEAR_UNCONDITIONAL,
                    s_head,
                    info.has_explicit_destroy_reason,
                    info.explicit_destroy_reason,
                    False,
                    False,
                )
            return DeinitabilityInfo(
                DeinitabilityKind.TRIVIAL_OR_IMPLICIT, s_head
            )

        if deinit_entry.condition.byte_length() == 0:
            return DeinitabilityInfo(
                DeinitabilityKind.TRIVIAL_OR_IMPLICIT, s_head
            )

        # Check preclusion under the struct's own trailing `where` clause alone
        # (`LITOps.cpp:1284-1290`). If already unsatisfiable, report unconditional linear.
        var empty_state = InferenceState()
        var precl_visited = List[String]()
        var precl_res = _eval_simple_condition_for_conformance(
            ctx,
            scope,
            empty_state,
            deinit_entry.condition,
            deinit_entry.else_message,
            header_assumptions,
            precl_visited,
        )
        var has_custom = (
            deinit_entry.has_else_message or info.has_explicit_destroy_reason
        )
        var custom_msg = (
            deinit_entry.else_message
            if deinit_entry.has_else_message
            else info.explicit_destroy_reason
        )
        if precl_res.is_does_not_conform():
            return DeinitabilityInfo(
                DeinitabilityKind.LINEAR_UNCONDITIONAL,
                s_head,
                has_custom,
                custom_msg,
                False,
                False,
            )

        # Substitute concrete generic arguments and combine caller + header assumptions.
        var arg_map = _bind_generic_args_into_state(
            ctx, info.param_names, s_args, state
        )
        var rewritten = _rewrite_condition_with_map(deinit_entry.condition, arg_map)
        var eff_assumptions = header_assumptions.copy()
        for ai in range(len(assumptions)):
            _append_unique(eff_assumptions, assumptions[ai])
        var eval_visited = List[String]()
        var eval_res = _eval_simple_condition_for_conformance(
            ctx,
            scope,
            state,
            rewritten,
            custom_msg,
            eff_assumptions,
            eval_visited,
        )
        if eval_res.is_conforms():
            return DeinitabilityInfo(
                DeinitabilityKind.CONDITIONAL_DEINITABLE,
                s_head,
                has_custom,
                custom_msg,
                True,
                False,
            )
        if eval_res.is_does_not_conform():
            return DeinitabilityInfo(
                DeinitabilityKind.LINEAR_CONDITIONAL,
                s_head,
                has_custom,
                custom_msg,
                True,
                False,
            )
        return DeinitabilityInfo(
            DeinitabilityKind.INDETERMINATE,
            s_head,
            has_custom,
            custom_msg,
            True,
            False,
        )

    # BaseImage (`std.mojoc`) declaration path.
    if sym.source_kind == SYMBOL_ORIGIN_BASE and ctx.state.base_image:
        var d_found = _find_decl_info_by_name_in_scope(
            ctx, scope, String("Deinitable")
        )
        ref img = ctx.state.base_image.value()
        var s_rec_opt = img.decl_record(sym.base_decl_idx)
        if not s_rec_opt:
            return DeinitabilityInfo(DeinitabilityKind.INDETERMINATE, s_head)
        var s_rec = s_rec_opt.value()
        if s_rec.kind == CoreDeclKind.TRAIT.code:
            var single = List[String]()
            single.append(s_head)
            return _resolve_trait_composition_deinitability(ctx, scope, single)
        if (
            s_rec.kind != CoreDeclKind.STRUCT.code
            and s_rec.kind != CoreDeclKind.ENUM.code
            and s_rec.kind != CoreDeclKind.UNION.code
        ):
            return DeinitabilityInfo(DeinitabilityKind.INDETERMINATE, s_head)
        if d_found[0] and d_found[0].value().source_kind == SYMBOL_ORIGIN_BASE:
            var base_res = _check_base_decl_conforms(
                img, sym.base_decl_idx, d_found[0].value().base_decl_idx
            )
            if base_res.is_conforms():
                return DeinitabilityInfo(
                    DeinitabilityKind.TRIVIAL_OR_IMPLICIT, s_head
                )
            if base_res.is_does_not_conform():
                return DeinitabilityInfo(
                    DeinitabilityKind.LINEAR_UNCONDITIONAL, s_head
                )
    return DeinitabilityInfo(DeinitabilityKind.INDETERMINATE, s_head)
