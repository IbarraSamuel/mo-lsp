"""Pattern-space exhaustiveness & unreachable-arm checker matching upstream Mojo 1.3.0.

Layer: `mo_v4.lifetimes` (depends only on `mo_v4.base`).

Supports `Bool`, `enum` (closed and `_enum_is_exhaustive = False`), `union`
(with payload arities), `struct` (keyword patterns), tuples (`Bool, Bool`,
nested tuples/structs), `Int`/`String`/open types, OR-patterns (`P1 | P2`),
guarded arms (never cover), unreachable arm warnings, empty `match` errors,
and exact upstream `Add missing cases` refactor scaffold formatting.

# upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:2296-3146
# upstream: Mojo/lib/MojoParser/ParserStmts.cpp:2520-2545
# upstream: Mojo/lib/MojoParser/ExprPatterns.h:261 (kMaxSuggestedCases = 8)
# upstream: Mojo/test/mojo-lsp-server/code-action-match*.test
"""

from std.collections import List

from mo_v4.base import DiagId, Diagnostic, Severity, TextSpan


comptime MAX_MATCH_PRODUCT_CELLS: Int = 1024
# Retained for public API compatibility; product flattening is governed solely
# by `MAX_MATCH_PRODUCT_CELLS` (upstream `ExprPatterns.cpp:2408-2422`).
comptime MAX_MATCH_PRODUCT_ARITY: Int = 8
comptime MAX_SUGGESTED_CASES: Int = 8
comptime MATCH_CODE_ACTION_TITLE: StaticString = "Add missing cases"
comptime MATCH_CODE_ACTION_KIND: StaticString = "refactor"


# ===-----------------------------------------------------------------------===#
# PatternSpace: flat arena description of a scrutinee type's value space
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct PatternSpaceKind(Equatable, TrivialRegisterPassable):
    var code: UInt8

    comptime CLOSED = Self(0)
    comptime UNIT = Self(1)
    comptime BOOL = Self(2)
    comptime ENUM = Self(3)
    comptime UNION = Self(4)
    comptime STRUCT = Self(5)
    comptime TUPLE = Self(6)
    comptime OPEN_CTORS = Self(7)
    comptime LITERAL_SET = Self(8)
    comptime TOO_COMPLEX = Self(9)


struct UnionVariantSpec(Copyable, Equatable, Movable):
    """Describes one `union` arm and its payload arity."""

    var name: String
    var payload_arity: Int

    def __init__(out self, name: String, payload_arity: Int = 0):
        self.name = name
        self.payload_arity = payload_arity if payload_arity >= 0 else 0

    def __eq__(self, rhs: Self) -> Bool:
        return self.name == rhs.name and self.payload_arity == rhs.payload_arity


struct PatternSpaceNode(Copyable, Movable):
    var kind: PatternSpaceKind
    var type_name: String
    var case_names: List[String]
    var payload_arities: List[Int]
    var field_names: List[String]
    var children: List[Int]
    var is_exhaustive: Bool

    def __init__(
        out self,
        kind: PatternSpaceKind,
        type_name: String = "",
        is_exhaustive: Bool = True,
    ):
        self.kind = kind
        self.type_name = type_name
        self.case_names = List[String]()
        self.payload_arities = List[Int]()
        self.field_names = List[String]()
        self.children = List[Int]()
        self.is_exhaustive = is_exhaustive


struct PatternSpace(Copyable, Movable):
    """Flat arena describing a match subject's pattern space (zero recursion)."""

    var root: Int
    var nodes: List[PatternSpaceNode]

    def __init__(out self):
        self.root = 0
        self.nodes = List[PatternSpaceNode]()
        self.nodes.append(PatternSpaceNode(PatternSpaceKind.OPEN_CTORS))

    def __init__(out self, root: Int, var nodes: List[PatternSpaceNode]):
        self.root = root
        self.nodes = nodes^

    @staticmethod
    def closed() -> Self:
        var nodes = List[PatternSpaceNode]()
        nodes.append(PatternSpaceNode(PatternSpaceKind.CLOSED))
        return Self(0, nodes^)

    @staticmethod
    def unit() -> Self:
        var nodes = List[PatternSpaceNode]()
        nodes.append(PatternSpaceNode(PatternSpaceKind.UNIT))
        return Self(0, nodes^)

    @staticmethod
    def bool_space() -> Self:
        var node = PatternSpaceNode(PatternSpaceKind.BOOL, String("Bool"))
        node.case_names.append(String("False"))
        node.case_names.append(String("True"))
        var nodes = List[PatternSpaceNode]()
        nodes.append(node^)
        return Self(0, nodes^)

    @staticmethod
    def enum_space(
        type_name: String,
        case_names: List[String],
        is_exhaustive: Bool = True,
    ) -> Self:
        var kind = (
            PatternSpaceKind.ENUM if is_exhaustive else PatternSpaceKind.OPEN_CTORS
        )
        var node = PatternSpaceNode(
            kind, type_name, is_exhaustive=is_exhaustive
        )
        for i in range(len(case_names)):
            node.case_names.append(_strip_leading_dot(case_names[i]))
        var nodes = List[PatternSpaceNode]()
        nodes.append(node^)
        return Self(0, nodes^)

    @staticmethod
    def union_space(
        type_name: String,
        variants: List[UnionVariantSpec],
        is_exhaustive: Bool = True,
    ) -> Self:
        var kind = (
            PatternSpaceKind.UNION if is_exhaustive else PatternSpaceKind.OPEN_CTORS
        )
        var node = PatternSpaceNode(
            kind, type_name, is_exhaustive=is_exhaustive
        )
        for i in range(len(variants)):
            node.case_names.append(_strip_leading_dot(variants[i].name))
            node.payload_arities.append(variants[i].payload_arity)
        var nodes = List[PatternSpaceNode]()
        nodes.append(node^)
        return Self(0, nodes^)

    @staticmethod
    def int_space() -> Self:
        var nodes = List[PatternSpaceNode]()
        nodes.append(
            PatternSpaceNode(
                PatternSpaceKind.LITERAL_SET, String("Int"), is_exhaustive=False
            )
        )
        return Self(0, nodes^)

    @staticmethod
    def string_space() -> Self:
        var nodes = List[PatternSpaceNode]()
        nodes.append(
            PatternSpaceNode(
                PatternSpaceKind.LITERAL_SET,
                String("String"),
                is_exhaustive=False,
            )
        )
        return Self(0, nodes^)

    @staticmethod
    def open_space(type_name: String = "") -> Self:
        var nodes = List[PatternSpaceNode]()
        nodes.append(
            PatternSpaceNode(
                PatternSpaceKind.OPEN_CTORS, type_name, is_exhaustive=False
            )
        )
        return Self(0, nodes^)

    @staticmethod
    def too_complex() -> Self:
        var nodes = List[PatternSpaceNode]()
        nodes.append(
            PatternSpaceNode(PatternSpaceKind.TOO_COMPLEX, is_exhaustive=False)
        )
        return Self(0, nodes^)

    @staticmethod
    def tuple_space(elems: List[PatternSpace]) -> Self:
        var nodes = List[PatternSpaceNode]()
        var root_node = PatternSpaceNode(PatternSpaceKind.TUPLE)
        nodes.append(root_node^)
        var child_roots = List[Int](capacity=len(elems))
        for i in range(len(elems)):
            var base = len(nodes)
            for j in range(len(elems[i].nodes)):
                var cloned = elems[i].nodes[j].copy()
                for c in range(len(cloned.children)):
                    cloned.children[c] += base
                nodes.append(cloned^)
            child_roots.append(base + elems[i].root)
        nodes[0].children = child_roots^
        return Self(0, nodes^)

    @staticmethod
    def struct_space(
        type_name: String,
        field_names: List[String],
        field_spaces: List[PatternSpace],
    ) -> Self:
        var nodes = List[PatternSpaceNode]()
        var root_node = PatternSpaceNode(PatternSpaceKind.STRUCT, type_name)
        for i in range(len(field_names)):
            root_node.field_names.append(field_names[i])
        nodes.append(root_node^)
        var n = len(field_spaces)
        if len(field_names) < n:
            n = len(field_names)
        var child_roots = List[Int](capacity=n)
        for i in range(n):
            var base = len(nodes)
            for j in range(len(field_spaces[i].nodes)):
                var cloned = field_spaces[i].nodes[j].copy()
                for c in range(len(cloned.children)):
                    cloned.children[c] += base
                nodes.append(cloned^)
            child_roots.append(base + field_spaces[i].root)
        nodes[0].children = child_roots^
        return Self(0, nodes^)


# ===-----------------------------------------------------------------------===#
# MatchPattern & MatchCaseInput
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct MatchPatternKind(Equatable, TrivialRegisterPassable):
    var code: UInt8

    comptime WILDCARD = Self(0)
    comptime LITERAL = Self(1)
    comptime CTOR = Self(2)
    comptime TUPLE = Self(3)
    comptime OR = Self(4)


struct MatchPatternNode(Copyable, Movable):
    var kind: MatchPatternKind
    var text: String
    var has_leading_dot: Bool
    var has_parens: Bool
    var arg_names: List[String]
    var children: List[Int]

    def __init__(
        out self,
        kind: MatchPatternKind,
        text: String = "",
        has_leading_dot: Bool = False,
        has_parens: Bool = False,
    ):
        self.kind = kind
        self.text = text
        self.has_leading_dot = has_leading_dot
        self.has_parens = has_parens
        self.arg_names = List[String]()
        self.children = List[Int]()


struct MatchPattern(Copyable, Movable):
    """Flat arena representation of a parsed `case <pattern>:` pattern."""

    var root: Int
    var nodes: List[MatchPatternNode]

    def __init__(out self):
        self.root = 0
        self.nodes = List[MatchPatternNode]()
        self.nodes.append(MatchPatternNode(MatchPatternKind.WILDCARD))

    def __init__(out self, root: Int, var nodes: List[MatchPatternNode]):
        self.root = root
        self.nodes = nodes^

    @staticmethod
    def wildcard() -> Self:
        return Self()

    @staticmethod
    def literal(text: String) -> Self:
        var nodes = List[MatchPatternNode]()
        nodes.append(MatchPatternNode(MatchPatternKind.LITERAL, text))
        return Self(0, nodes^)

    @staticmethod
    def bool_lit(val: Bool) -> Self:
        return Self.literal(String("True") if val else String("False"))

    @staticmethod
    def int_lit(val: Int) -> Self:
        return Self.literal(String(val))

    @staticmethod
    def ctor(
        name: String,
        args: List[MatchPattern] = List[MatchPattern](),
        field_names: List[String] = List[String](),
        has_leading_dot: Bool = True,
        has_parens: Bool = False,
    ) -> Self:
        var clean = _strip_leading_dot(name)
        var nodes = List[MatchPatternNode]()
        var root_node = MatchPatternNode(
            MatchPatternKind.CTOR,
            clean,
            has_leading_dot=has_leading_dot,
            has_parens=has_parens or len(args) > 0,
        )
        for i in range(len(field_names)):
            root_node.arg_names.append(field_names[i])
        nodes.append(root_node^)
        var child_roots = List[Int](capacity=len(args))
        for i in range(len(args)):
            var base = len(nodes)
            for j in range(len(args[i].nodes)):
                var cloned = args[i].nodes[j].copy()
                for c in range(len(cloned.children)):
                    cloned.children[c] += base
                nodes.append(cloned^)
            child_roots.append(base + args[i].root)
        nodes[0].children = child_roots^
        return Self(0, nodes^)

    @staticmethod
    def tuple_pat(elems: List[MatchPattern]) -> Self:
        var nodes = List[MatchPatternNode]()
        nodes.append(MatchPatternNode(MatchPatternKind.TUPLE))
        var child_roots = List[Int](capacity=len(elems))
        for i in range(len(elems)):
            var base = len(nodes)
            for j in range(len(elems[i].nodes)):
                var cloned = elems[i].nodes[j].copy()
                for c in range(len(cloned.children)):
                    cloned.children[c] += base
                nodes.append(cloned^)
            child_roots.append(base + elems[i].root)
        nodes[0].children = child_roots^
        return Self(0, nodes^)

    @staticmethod
    def or_pat(alts: List[MatchPattern]) -> Self:
        var nodes = List[MatchPatternNode]()
        nodes.append(MatchPatternNode(MatchPatternKind.OR))
        var child_roots = List[Int](capacity=len(alts))
        for i in range(len(alts)):
            var base = len(nodes)
            for j in range(len(alts[i].nodes)):
                var cloned = alts[i].nodes[j].copy()
                for c in range(len(cloned.children)):
                    cloned.children[c] += base
                nodes.append(cloned^)
            child_roots.append(base + alts[i].root)
        nodes[0].children = child_roots^
        return Self(0, nodes^)

    @staticmethod
    def parse(text: String) -> Self:
        """Parse Mojo case pattern syntax (`_`, `True`, `.some(_)`, `True, _`,
        `Flags(a=True, b=False)`, `a | b`, `.eof()`, `.span(_, _)`).
        """
        var trimmed = _trim_ascii(text)
        if trimmed.byte_length() == 0 or trimmed == "_":
            return Self.wildcard()

        var or_parts = _split_top_level(trimmed, Byte(ord("|")))
        if len(or_parts) > 1:
            var alts = List[MatchPattern](capacity=len(or_parts))
            for i in range(len(or_parts)):
                alts.append(Self.parse(or_parts[i]))
            return Self.or_pat(alts)

        var comma_parts = _split_top_level(trimmed, Byte(ord(",")))
        if len(comma_parts) > 1:
            var elems = List[MatchPattern](capacity=len(comma_parts))
            for i in range(len(comma_parts)):
                elems.append(Self.parse(comma_parts[i]))
            return Self.tuple_pat(elems)

        # Strip trailing top-level `as <name>` binding (e.g. `(0, 1) as p`, `_ as s`).
        var as_lhs = _strip_trailing_as(trimmed)
        if as_lhs.byte_length() < trimmed.byte_length():
            return Self.parse(as_lhs)

        # Strip leading `var` / `ref` / `ref[...]` binding prefixes (incl. nested `var ref x`).
        var stripped_kw = _strip_leading_bind_kw(trimmed)
        if stripped_kw.byte_length() < trimmed.byte_length():
            return Self.parse(stripped_kw)

        var b = trimmed.as_bytes()
        var n = len(b)
        if n >= 2 and b[0] == Byte(ord("(")) and b[n - 1] == Byte(ord(")")):
            if _matching_close_paren(b, 0) == n - 1:
                var inner = _trim_ascii(_slice_str(b, 1, n - 1))
                if inner.byte_length() == 0:
                    return Self.tuple_pat(List[MatchPattern]())
                var inner_parts = _split_top_level(inner, Byte(ord(",")))
                if len(inner_parts) > 1:
                    var elems = List[MatchPattern](capacity=len(inner_parts))
                    for i in range(len(inner_parts)):
                        elems.append(Self.parse(inner_parts[i]))
                    return Self.tuple_pat(elems)
                return Self.parse(inner)

        # Explicit equality comparison pattern `== expr`: never treat as ctor or wildcard.
        if n >= 2 and b[0] == Byte(ord("=")) and b[1] == Byte(ord("=")):
            return Self.literal(trimmed)

        # Brace initializer-list struct pattern: `{field = pat, ...}`
        if n >= 2 and b[0] == Byte(ord("{")) and b[n - 1] == Byte(ord("}")):
            if _matching_close_brace(b, 0) == n - 1:
                var inner = _trim_ascii(_slice_str(b, 1, n - 1))
                if inner.byte_length() > 0:
                    var parts = _split_top_level(inner, Byte(ord(",")))
                    var args = List[MatchPattern]()
                    var fnames = List[String]()
                    var all_named = True
                    var saw_any = False
                    for i in range(len(parts)):
                        var p = _trim_ascii(parts[i])
                        if p.byte_length() == 0:
                            continue
                        var pb = p.as_bytes()
                        var eq_idx = _find_top_level_char(pb, Byte(ord("=")))
                        if eq_idx <= 0 or (eq_idx + 1 < len(pb) and pb[eq_idx + 1] == Byte(ord("="))):
                            all_named = False
                            break
                        var lhs = _trim_ascii(_slice_str(pb, 0, eq_idx))
                        if not _is_plain_ident_ms(lhs):
                            all_named = False
                            break
                        fnames.append(lhs)
                        args.append(Self.parse(_slice_str(pb, eq_idx + 1, len(pb))))
                        saw_any = True
                    if all_named and saw_any:
                        return Self.ctor(
                            String(""),
                            args,
                            fnames,
                            has_leading_dot=False,
                            has_parens=False,
                        )

        # Constructor / union / struct pattern: `Name(...)` or `.name(...)`
        var open_idx = _find_top_level_char(b, Byte(ord("(")))
        if open_idx > 0 and b[n - 1] == Byte(ord(")")) and _matching_close_paren(b, open_idx) == n - 1:
            var head = _trim_ascii(_slice_str(b, 0, open_idx))
            if not _is_dotted_ident_ms(head):
                return Self.literal(trimmed)
            var body = _trim_ascii(_slice_str(b, open_idx + 1, n - 1))
            var has_dot = head.byte_length() > 0 and head.as_bytes()[0] == Byte(
                ord(".")
            )
            var name = _strip_leading_dot(head)
            if not has_dot:
                var qdot = _last_char(name.as_bytes(), Byte(ord(".")))
                if qdot >= 0 and qdot + 1 < len(name.as_bytes()):
                    var stripped = _slice_str(
                        name.as_bytes(), qdot + 1, len(name.as_bytes())
                    )
                    name = stripped^
            var args = List[MatchPattern]()
            var fnames = List[String]()
            if body.byte_length() > 0:
                var parts = _split_top_level(body, Byte(ord(",")))
                for i in range(len(parts)):
                    var p = _trim_ascii(parts[i])
                    if p.byte_length() == 0:
                        continue
                    var eq_idx = _find_top_level_char(
                        p.as_bytes(), Byte(ord("="))
                    )
                    if eq_idx > 0:
                        var pb = p.as_bytes()
                        var is_eq_eq = eq_idx + 1 < len(pb) and pb[
                            eq_idx + 1
                        ] == Byte(ord("="))
                        if not is_eq_eq:
                            fnames.append(
                                _trim_ascii(_slice_str(pb, 0, eq_idx))
                            )
                            args.append(
                                Self.parse(_slice_str(pb, eq_idx + 1, len(pb)))
                            )
                            continue
                    fnames.append(String(""))
                    args.append(Self.parse(p))
            return Self.ctor(
                name,
                args,
                fnames,
                has_leading_dot=has_dot,
                has_parens=True,
            )

        if b[0] == Byte(ord(".")):
            var after_dot = _strip_leading_dot(trimmed)
            return Self.ctor(
                after_dot,
                List[MatchPattern](),
                List[String](),
                has_leading_dot=True,
                has_parens=False,
            )

        if trimmed == "True" or trimmed == "False":
            return Self.literal(trimmed)

        if _looks_like_literal(trimmed):
            return Self.literal(trimmed)

        # Qualified enum name like `Color.Red`
        var dot_idx = _last_char(b, Byte(ord(".")))
        if dot_idx >= 0 and dot_idx + 1 < n and _is_dotted_ident_ms(trimmed):
            return Self.ctor(
                _slice_str(b, dot_idx + 1, n),
                List[MatchPattern](),
                List[String](),
                has_leading_dot=False,
                has_parens=False,
            )

        # Bare identifier in Mojo `match` without parens acts as a binding wildcard
        # (unless it matches an explicit ctor name in the covering space).
        return Self.literal(trimmed)

    def is_irrefutable(self) -> Bool:
        return _pat_is_irrefutable(self, self.root)


def _pat_is_irrefutable(pat: MatchPattern, idx: Int) -> Bool:
    if idx < 0 or idx >= len(pat.nodes):
        return False
    ref n = pat.nodes[idx]
    if _is_binding_wildcard_node(n):
        return True
    if n.kind == MatchPatternKind.CTOR and n.text.byte_length() == 0 and len(n.arg_names) > 0:
        return _all_subpatterns_irrefutable(pat, n)
    if n.kind == MatchPatternKind.TUPLE:
        for i in range(len(n.children)):
            if not _pat_is_irrefutable(pat, n.children[i]):
                return False
        return True
    if n.kind == MatchPatternKind.OR:
        for i in range(len(n.children)):
            if _pat_is_irrefutable(pat, n.children[i]):
                return True
        return False
    return False


struct MatchCaseInput(Copyable, Movable):
    """One `case` arm passed to `check_match_exhaustiveness`."""

    var pattern: MatchPattern
    var has_guard: Bool
    var span: TextSpan
    var case_indent: Int
    var body_indent: Int

    def __init__(
        out self,
        var pattern: MatchPattern,
        has_guard: Bool = False,
        span: TextSpan = TextSpan.unknown(),
        case_indent: Int = 4,
        body_indent: Int = 8,
        is_same_line_body: Bool = False,
    ):
        self.pattern = pattern^
        self.has_guard = has_guard
        self.span = span.copy()
        self.case_indent = case_indent if case_indent >= 0 else 0
        # upstream: ParserStmts.cpp:2521-2523 — same-line body indents one level below `case`.
        if is_same_line_body:
            self.body_indent = self.case_indent + 4
        else:
            self.body_indent = body_indent if body_indent >= 0 else (
                self.case_indent + 4
            )

    @staticmethod
    def from_text(
        pattern_text: String,
        has_guard: Bool = False,
        span: TextSpan = TextSpan.unknown(),
        case_indent: Int = 4,
        body_indent: Int = 8,
        is_same_line_body: Bool = False,
    ) -> Self:
        return Self(
            MatchPattern.parse(pattern_text),
            has_guard=has_guard,
            span=span,
            case_indent=case_indent,
            body_indent=body_indent,
            is_same_line_body=is_same_line_body,
        )


# ===-----------------------------------------------------------------------===#
# MatchCoveringSpace
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct MatchCoveringSpaceKind(Equatable, TrivialRegisterPassable):
    var code: UInt8

    comptime CLOSED = Self(0)
    comptime FINITE_CTORS = Self(1)
    comptime PRODUCT = Self(2)
    comptime OPEN_CTORS = Self(3)
    comptime LITERAL_SET = Self(4)
    comptime TOO_COMPLEX = Self(5)


struct MatchDim(Copyable, Movable):
    """One finite leaf dimension in a flattened `PRODUCT` covering space."""

    var path_indices: List[Int]
    var path_is_struct_field: List[Bool]
    var path_field_names: List[String]
    var struct_type_names: List[String]
    var case_names: List[String]
    var payload_arities: List[Int]
    var is_bool: Bool
    var is_union: Bool

    def __init__(out self):
        self.path_indices = List[Int]()
        self.path_is_struct_field = List[Bool]()
        self.path_field_names = List[String]()
        self.struct_type_names = List[String]()
        self.case_names = List[String]()
        self.payload_arities = List[Int]()
        self.is_bool = False
        self.is_union = False


struct _PathFrame(Copyable, Movable):
    var indices: List[Int]
    var is_field: List[Bool]
    var field_names: List[String]
    var type_names: List[String]

    def __init__(out self):
        self.indices = List[Int]()
        self.is_field = List[Bool]()
        self.field_names = List[String]()
        self.type_names = List[String]()


def _space_contains_too_complex(space: PatternSpace, root_idx: Int) -> Bool:
    var stack = List[Int]()
    stack.append(root_idx)
    while len(stack) > 0:
        var idx = stack.pop()
        if idx < 0 or idx >= len(space.nodes):
            continue
        ref n = space.nodes[idx]
        if n.kind == PatternSpaceKind.TOO_COMPLEX:
            return True
        for i in range(len(n.children)):
            stack.append(n.children[i])
    return False


def _flatten_product_dims(
    space: PatternSpace,
    node_idx: Int,
    path: _PathFrame,
    mut dims: List[MatchDim],
) -> Bool:
    """Flatten nested tuples/structs into leaf finite dimensions.

    # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:2316-2373
    Returns `False` if any leaf is non-finite (cell limit is enforced by caller).
    """
    if node_idx < 0 or node_idx >= len(space.nodes):
        return False
    ref n = space.nodes[node_idx]
    if n.kind == PatternSpaceKind.BOOL:
        var d = MatchDim()
        d.path_indices = path.indices.copy()
        d.path_is_struct_field = path.is_field.copy()
        d.path_field_names = path.field_names.copy()
        d.struct_type_names = path.type_names.copy()
        d.case_names = n.case_names.copy()
        d.is_bool = True
        d.is_union = False
        dims.append(d^)
        return True
    if n.kind == PatternSpaceKind.ENUM or n.kind == PatternSpaceKind.UNION:
        if not n.is_exhaustive or len(n.case_names) == 0:
            return False
        var d = MatchDim()
        d.path_indices = path.indices.copy()
        d.path_is_struct_field = path.is_field.copy()
        d.path_field_names = path.field_names.copy()
        d.struct_type_names = path.type_names.copy()
        d.case_names = n.case_names.copy()
        d.payload_arities = n.payload_arities.copy()
        d.is_bool = False
        d.is_union = n.kind == PatternSpaceKind.UNION
        dims.append(d^)
        return True
    if n.kind == PatternSpaceKind.TUPLE:
        if len(n.children) == 0:
            return True
        for i in range(len(n.children)):
            var child_path = path.copy()
            child_path.indices.append(i)
            child_path.is_field.append(False)
            child_path.field_names.append(String(""))
            child_path.type_names.append(String(""))
            if not _flatten_product_dims(
                space, n.children[i], child_path, dims
            ):
                return False
        return True
    if n.kind == PatternSpaceKind.STRUCT:
        if len(n.children) == 0:
            return True
        for i in range(len(n.children)):
            var child_path = path.copy()
            child_path.indices.append(i)
            child_path.is_field.append(True)
            var fnm = n.field_names[i] if i < len(n.field_names) else String("")
            child_path.field_names.append(fnm)
            child_path.type_names.append(n.type_name)
            if not _flatten_product_dims(
                space, n.children[i], child_path, dims
            ):
                return False
        return True
    return False


struct MatchCoveringSpace(Copyable, Movable):
    """Remaining uncovered value space for a `match` statement.

    # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:2296-2945
    """

    var kind: MatchCoveringSpaceKind
    var root_space: PatternSpace
    var is_bool: Bool
    var is_union: Bool
    var case_names: List[String]
    var payload_arities: List[Int]
    var remaining: List[Bool]
    var dims: List[MatchDim]
    var strides: List[Int]
    var cells: List[Bool]
    var matched_literals: List[String]

    def __init__(out self):
        self.kind = MatchCoveringSpaceKind.OPEN_CTORS
        self.root_space = PatternSpace()
        self.is_bool = False
        self.is_union = False
        self.case_names = List[String]()
        self.payload_arities = List[Int]()
        self.remaining = List[Bool]()
        self.dims = List[MatchDim]()
        self.strides = List[Int]()
        self.cells = List[Bool]()
        self.matched_literals = List[String]()

    @staticmethod
    def from_pattern_space(space: PatternSpace) -> Self:
        var out = Self()
        out.root_space = space.copy()
        if space.root < 0 or space.root >= len(space.nodes):
            out.kind = MatchCoveringSpaceKind.TOO_COMPLEX
            return out^
        ref r = space.nodes[space.root]
        if r.kind == PatternSpaceKind.CLOSED:
            out.kind = MatchCoveringSpaceKind.CLOSED
            return out^
        if r.kind == PatternSpaceKind.UNIT:
            out.kind = MatchCoveringSpaceKind.FINITE_CTORS
            out.case_names.append(String("()"))
            out.remaining.append(True)
            return out^
        if r.kind == PatternSpaceKind.BOOL:
            out.kind = MatchCoveringSpaceKind.FINITE_CTORS
            out.is_bool = True
            out.case_names = r.case_names.copy()
            for _ in range(len(out.case_names)):
                out.remaining.append(True)
            return out^
        if r.kind == PatternSpaceKind.ENUM or r.kind == PatternSpaceKind.UNION:
            if not r.is_exhaustive:
                out.kind = MatchCoveringSpaceKind.OPEN_CTORS
                out.is_union = r.kind == PatternSpaceKind.UNION
                out.case_names = r.case_names.copy()
                out.payload_arities = r.payload_arities.copy()
                for _ in range(len(out.case_names)):
                    out.remaining.append(True)
                return out^
            out.kind = MatchCoveringSpaceKind.FINITE_CTORS
            out.is_union = r.kind == PatternSpaceKind.UNION
            out.case_names = r.case_names.copy()
            out.payload_arities = r.payload_arities.copy()
            for _ in range(len(out.case_names)):
                out.remaining.append(True)
            return out^
        if r.kind == PatternSpaceKind.TUPLE or r.kind == PatternSpaceKind.STRUCT:
            var dims = List[MatchDim]()
            if not _flatten_product_dims(space, space.root, _PathFrame(), dims):
                # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:2435-2439
                if _space_contains_too_complex(space, space.root):
                    out.kind = MatchCoveringSpaceKind.TOO_COMPLEX
                else:
                    out.kind = MatchCoveringSpaceKind.LITERAL_SET
                return out^
            if len(dims) == 0:
                out.kind = MatchCoveringSpaceKind.CLOSED
                return out^
            var total = 1
            var strides = List[Int](capacity=len(dims))
            for _ in range(len(dims)):
                strides.append(1)
            for d in range(len(dims) - 1, -1, -1):
                strides[d] = total
                var c = len(dims[d].case_names)
                if c <= 0 or total > MAX_MATCH_PRODUCT_CELLS // c:
                    out.kind = MatchCoveringSpaceKind.TOO_COMPLEX
                    return out^
                total *= c
            out.kind = MatchCoveringSpaceKind.PRODUCT
            out.dims = dims^
            out.strides = strides^
            for _ in range(total):
                out.cells.append(True)
            return out^
        if r.kind == PatternSpaceKind.LITERAL_SET:
            out.kind = MatchCoveringSpaceKind.LITERAL_SET
            return out^
        if r.kind == PatternSpaceKind.TOO_COMPLEX:
            out.kind = MatchCoveringSpaceKind.TOO_COMPLEX
            return out^
        out.kind = MatchCoveringSpaceKind.OPEN_CTORS
        if len(r.case_names) > 0:
            out.case_names = r.case_names.copy()
            out.payload_arities = r.payload_arities.copy()
            for _ in range(len(out.case_names)):
                out.remaining.append(True)
        return out^

    def is_fully_covered(self) -> Bool:
        if self.kind == MatchCoveringSpaceKind.CLOSED:
            return True
        if self.kind == MatchCoveringSpaceKind.FINITE_CTORS:
            for i in range(len(self.remaining)):
                if self.remaining[i]:
                    return False
            return True
        if self.kind == MatchCoveringSpaceKind.PRODUCT:
            for i in range(len(self.cells)):
                if self.cells[i]:
                    return False
            return True
        return False

    def _close_all(mut self) -> Bool:
        if self.is_fully_covered():
            return False
        if self.kind == MatchCoveringSpaceKind.FINITE_CTORS:
            for i in range(len(self.remaining)):
                self.remaining[i] = False
        elif self.kind == MatchCoveringSpaceKind.PRODUCT:
            for i in range(len(self.cells)):
                self.cells[i] = False
        else:
            self.kind = MatchCoveringSpaceKind.CLOSED
        return True

    def subtract(mut self, pattern: MatchPattern) -> Bool:
        """Subtract `pattern` from this covering space.

        Returns `True` if `pattern` covered at least one previously uncovered value
        (or conservatively when coverage is refutable/too complex). Returns `False`
        when the arm is provably unreachable/redundant.
        """
        return self._subtract_node(pattern, pattern.root)

    def _subtract_node(mut self, pattern: MatchPattern, node_idx: Int) -> Bool:
        if self.is_fully_covered():
            return False
        if node_idx < 0 or node_idx >= len(pattern.nodes):
            return False
        ref n = pattern.nodes[node_idx]

        if n.kind == MatchPatternKind.OR:
            var hit_any = False
            for i in range(len(n.children)):
                if self._subtract_node(pattern, n.children[i]):
                    hit_any = True
            return hit_any

        if n.kind == MatchPatternKind.WILDCARD:
            return self._close_all()

        if self.kind == MatchCoveringSpaceKind.TOO_COMPLEX:
            return True

        if self.kind == MatchCoveringSpaceKind.OPEN_CTORS:
            if _pat_is_irrefutable(pattern, node_idx):
                return self._close_all()
            if len(self.case_names) > 0:
                var match_name = _strip_leading_dot(n.text)
                var idx = _find_str(self.case_names, match_name)
                if idx >= 0:
                    if not self.remaining[idx]:
                        return False
                    if not _all_subpatterns_irrefutable(pattern, n):
                        return True
                    self.remaining[idx] = False
                    return True
            return True

        if self.kind == MatchCoveringSpaceKind.LITERAL_SET:
            if _pat_is_irrefutable(pattern, node_idx):
                return self._close_all()
            if n.kind == MatchPatternKind.LITERAL:
                var key = n.text
                for i in range(len(self.matched_literals)):
                    if self.matched_literals[i] == key:
                        return False
                self.matched_literals.append(key)
                return True
            return True

        if self.kind == MatchCoveringSpaceKind.FINITE_CTORS:
            var match_name = _strip_leading_dot(n.text)
            if (
                n.kind == MatchPatternKind.TUPLE
                and len(n.children) == 0
                and len(self.case_names) == 1
                and self.case_names[0] == "()"
            ):
                if self.remaining[0]:
                    self.remaining[0] = False
                    return True
                return False
            var idx = _find_str(self.case_names, match_name)
            if idx < 0:
                # Bare identifier not matching a known constructor binds all values.
                if _is_binding_wildcard_node(n):
                    return self._close_all()
                return False
            if not self.remaining[idx]:
                return False
            # For constructor/union payload arms, only close the arm when all
            # subpatterns are irrefutable (or no subpatterns were given).
            if not _all_subpatterns_irrefutable(pattern, n):
                return True
            self.remaining[idx] = False
            return True

        if self.kind == MatchCoveringSpaceKind.PRODUCT:
            var any_hit = False
            var indices = List[Int](capacity=len(self.dims))
            for _ in range(len(self.dims)):
                indices.append(0)
            for cell in range(len(self.cells)):
                if not self.cells[cell]:
                    continue
                self._decode_cell(cell, indices)
                var mres = _product_pattern_matches_cell(
                    pattern,
                    node_idx,
                    self.dims,
                    indices,
                    0,
                )
                if mres == 2:
                    self.cells[cell] = False
                    any_hit = True
                elif mres == 1:
                    any_hit = True
            return any_hit

        return False

    def _decode_cell(self, cell: Int, mut indices: List[Int]):
        var rem = cell
        for d in range(len(self.dims)):
            var st = self.strides[d]
            indices[d] = rem // st
            rem = rem % st

    def missing_case_names(
        self, max_count: Int = MAX_SUGGESTED_CASES
    ) -> Tuple[List[String], Int]:
        """Return `(sample_names, total_missing)` without leading dots on ctors."""
        var names = List[String]()
        var total = 0
        if self.kind == MatchCoveringSpaceKind.FINITE_CTORS:
            for i in range(len(self.remaining)):
                if not self.remaining[i]:
                    continue
                total += 1
                if len(names) < max_count:
                    names.append(self.case_names[i])
        elif self.kind == MatchCoveringSpaceKind.PRODUCT:
            var indices = List[Int](capacity=len(self.dims))
            for _ in range(len(self.dims)):
                indices.append(0)
            for cell in range(len(self.cells)):
                if not self.cells[cell]:
                    continue
                total += 1
                if len(names) < max_count:
                    self._decode_cell(cell, indices)
                    # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:2579-2591 (formatProductWitness)
                    var witness = String("")
                    for d in range(len(self.dims)):
                        if d > 0:
                            witness += ", "
                        witness += self.dims[d].case_names[indices[d]]
                    names.append(witness^)
        return (names^, total)

    def missing_case_patterns(
        self, max_count: Int = MAX_SUGGESTED_CASES
    ) -> List[String]:
        """Return exact upstream case pattern spellings for missing arms."""
        var out = List[String]()
        if (
            self.kind == MatchCoveringSpaceKind.OPEN_CTORS
            or self.kind == MatchCoveringSpaceKind.LITERAL_SET
        ):
            out.append(String("_"))
            return out^
        if self.kind == MatchCoveringSpaceKind.FINITE_CTORS:
            for i in range(len(self.remaining)):
                if not self.remaining[i]:
                    continue
                if len(out) >= max_count:
                    break
                var arity = (
                    self.payload_arities[i]
                    if i < len(self.payload_arities)
                    else 0
                )
                out.append(
                    _spell_case_pattern(
                        self.case_names[i], self.is_bool, self.is_union, arity
                    )
                )
        elif self.kind == MatchCoveringSpaceKind.PRODUCT:
            var indices = List[Int](capacity=len(self.dims))
            for _ in range(len(self.dims)):
                indices.append(0)
            for cell in range(len(self.cells)):
                if not self.cells[cell]:
                    continue
                if len(out) >= max_count:
                    break
                self._decode_cell(cell, indices)
                out.append(self._spell_product_cell(indices))
        return out^

    def all_subject_patterns(
        self, max_count: Int = MAX_SUGGESTED_CASES
    ) -> List[String]:
        """Spell every constructor/cell of the subject (used for empty `match`)."""
        var fresh = MatchCoveringSpace.from_pattern_space(self.root_space)
        return fresh.missing_case_patterns(max_count)

    def _spell_product_cell(self, indices: List[Int]) -> String:
        return _spell_product_subtree(self.dims, indices, 0, False)


# ===-----------------------------------------------------------------------===#
# Product matching & upstream spelling helpers
# ===-----------------------------------------------------------------------===#


def _is_binding_wildcard_node(n: MatchPatternNode) -> Bool:
    if n.kind == MatchPatternKind.WILDCARD:
        return True
    if (
        n.kind == MatchPatternKind.LITERAL
        and n.text != "True"
        and n.text != "False"
        and n.text != "None"
        and _is_plain_ident_ms(n.text)
    ):
        return True
    return False


def _init_brace_pat_is_irrefutable(text: String) -> Bool:
    var trimmed = _trim_ascii(text)
    var b = trimmed.as_bytes()
    var n = len(b)
    if n < 2 or b[0] != Byte(ord("{")) or b[n - 1] != Byte(ord("}")):
        return False
    var inner = _trim_ascii(_slice_str(b, 1, n - 1))
    if inner.byte_length() == 0:
        return False
    var parts = _split_top_level(inner, Byte(ord(",")))
    var saw_any = False
    for i in range(len(parts)):
        var p = _trim_ascii(parts[i])
        if p.byte_length() == 0:
            continue
        var pb = p.as_bytes()
        var eq_i = _find_top_level_char(pb, Byte(ord("=")))
        if eq_i <= 0:
            return False
        if eq_i + 1 < len(pb) and pb[eq_i + 1] == Byte(ord("=")):
            return False
        var lhs = _trim_ascii(_slice_str(pb, 0, eq_i))
        if not _is_plain_ident_ms(lhs):
            return False
        var rhs = _trim_ascii(_slice_str(pb, eq_i + 1, len(pb)))
        if not MatchPattern.parse(rhs).is_irrefutable():
            return False
        saw_any = True
    return saw_any


def _subpat_is_irrefutable(pat: MatchPattern, idx: Int) -> Bool:
    if idx < 0 or idx >= len(pat.nodes):
        return False
    ref n = pat.nodes[idx]
    if _is_binding_wildcard_node(n):
        return True
    if n.kind == MatchPatternKind.CTOR and n.text.byte_length() == 0 and len(n.arg_names) > 0:
        return _all_subpatterns_irrefutable(pat, n)
    if n.kind == MatchPatternKind.LITERAL and _init_brace_pat_is_irrefutable(n.text):
        return True
    if n.kind == MatchPatternKind.TUPLE:
        for i in range(len(n.children)):
            if not _subpat_is_irrefutable(pat, n.children[i]):
                return False
        return True
    if n.kind == MatchPatternKind.OR:
        for i in range(len(n.children)):
            if _subpat_is_irrefutable(pat, n.children[i]):
                return True
        return False
    return False


def _all_subpatterns_irrefutable(
    pat: MatchPattern, n: MatchPatternNode
) -> Bool:
    for i in range(len(n.children)):
        if not _subpat_is_irrefutable(pat, n.children[i]):
            return False
    return True


def _product_pattern_matches_cell(
    pat: MatchPattern,
    node_idx: Int,
    dims: List[MatchDim],
    indices: List[Int],
    depth: Int,
) -> Int:
    """Return 0 = no match, 1 = partial/refutable match, 2 = full exact match."""
    if node_idx < 0 or node_idx >= len(pat.nodes):
        return 0
    ref n = pat.nodes[node_idx]
    if n.kind == MatchPatternKind.WILDCARD:
        return 2
    if n.kind == MatchPatternKind.OR:
        var best = 0
        for i in range(len(n.children)):
            var r = _product_pattern_matches_cell(
                pat, n.children[i], dims, indices, depth
            )
            if r > best:
                best = r
        return best

    # Leaf dimension at this depth?
    if len(dims) > 0:
        var leaf_d = -1
        for d in range(len(dims)):
            if len(dims[d].path_indices) == depth:
                leaf_d = d
                break
        if leaf_d >= 0:
            var target = dims[leaf_d].case_names[indices[leaf_d]]
            var pat_name = _strip_leading_dot(n.text)
            if _is_binding_wildcard_node(n):
                return 2
            if pat_name != target:
                return 0
            if _all_subpatterns_irrefutable(pat, n):
                return 2
            return 1

    # Compound tuple or struct pattern matching child dimensions at `depth`.
    if n.kind == MatchPatternKind.TUPLE or n.kind == MatchPatternKind.CTOR:
        var result = 2
        for ci in range(len(n.children)):
            var child_idx = n.children[ci]
            var fname = n.arg_names[ci] if ci < len(n.arg_names) else String("")
            # Find matching child slot index at `depth`.
            var sub_dims = List[MatchDim]()
            var sub_indices = List[Int]()
            for d in range(len(dims)):
                if len(dims[d].path_indices) <= depth:
                    continue
                var match_slot = False
                if fname.byte_length() > 0:
                    if (
                        depth < len(dims[d].path_is_struct_field)
                        and dims[d].path_is_struct_field[depth]
                        and dims[d].path_field_names[depth] == fname
                    ):
                        match_slot = True
                else:
                    if dims[d].path_indices[depth] == ci:
                        match_slot = True
                if match_slot:
                    sub_dims.append(dims[d].copy())
                    sub_indices.append(indices[d])
            if len(sub_dims) == 0:
                continue
            var sub_res = _product_pattern_matches_cell(
                pat, child_idx, sub_dims, sub_indices, depth + 1
            )
            if sub_res == 0:
                return 0
            if sub_res == 1:
                result = 1
        return result

    if _is_binding_wildcard_node(n):
        return 2
    return 0


def _spell_case_pattern(
    name: String, is_bool: Bool, is_union: Bool, payload_arity: Int
) -> String:
    """Upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:2843 (spellCasePattern)."""
    if is_bool:
        return name
    if is_union:
        var s = String(".")
        s += name
        s += "("
        for i in range(payload_arity):
            if i > 0:
                s += ", "
            s += "_"
        s += ")"
        return s^
    if name == "()":
        return name
    var s = String(".")
    s += name
    return s^


def _spell_product_subtree(
    dims: List[MatchDim],
    indices: List[Int],
    depth: Int,
    parenthesize: Bool,
) -> String:
    """Upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:2865 (spellProductCell)."""
    if len(dims) == 0:
        return String("")
    if len(dims) == 1 and len(dims[0].path_indices) == depth:
        var idx = indices[0]
        var arity = (
            dims[0].payload_arities[idx]
            if idx < len(dims[0].payload_arities)
            else 0
        )
        return _spell_case_pattern(
            dims[0].case_names[idx], dims[0].is_bool, dims[0].is_union, arity
        )

    # Collect unique child slot ids at `depth` in declaration order.
    var slot_ids = List[Int]()
    var slot_is_field = List[Bool]()
    var slot_fnames = List[String]()
    var struct_type = String("")
    for d in range(len(dims)):
        if depth >= len(dims[d].path_indices):
            continue
        var sid = dims[d].path_indices[depth]
        var seen = False
        for k in range(len(slot_ids)):
            if slot_ids[k] == sid:
                seen = True
                break
        if not seen:
            slot_ids.append(sid)
            var is_f = (
                dims[d].path_is_struct_field[depth]
                if depth < len(dims[d].path_is_struct_field)
                else False
            )
            slot_is_field.append(is_f)
            var fnm = (
                dims[d].path_field_names[depth]
                if depth < len(dims[d].path_field_names)
                else String("")
            )
            slot_fnames.append(fnm)
            if is_f and struct_type.byte_length() == 0:
                if depth < len(dims[d].struct_type_names):
                    struct_type = dims[d].struct_type_names[depth]

    var is_struct = len(slot_is_field) > 0 and slot_is_field[0]
    var out = String("")
    if is_struct:
        out += struct_type
        out += "("
    elif parenthesize:
        out += "("

    for s_i in range(len(slot_ids)):
        if s_i > 0:
            out += ", "
        if slot_is_field[s_i]:
            out += slot_fnames[s_i]
            out += "="
        var sub_dims = List[MatchDim]()
        var sub_indices = List[Int]()
        for d in range(len(dims)):
            if (
                depth < len(dims[d].path_indices)
                and dims[d].path_indices[depth] == slot_ids[s_i]
            ):
                sub_dims.append(dims[d].copy())
                sub_indices.append(indices[d])
        out += _spell_product_subtree(sub_dims, sub_indices, depth + 1, True)

    if is_struct or parenthesize:
        out += ")"
    return out^


# ===-----------------------------------------------------------------------===#
# Public entry points & formatting
# ===-----------------------------------------------------------------------===#


def _spaces(count: Int) -> String:
    var out = String("")
    for _ in range(count):
        out += " "
    return out^


def format_case_arms(
    patterns: List[String], case_indent: Int, body_indent: Int
) -> String:
    """Upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:2934 (formatCaseArms)."""
    var ci = _spaces(case_indent)
    var bi = _spaces(body_indent)
    var out = String("")
    for i in range(len(patterns)):
        out += "\n"
        out += ci
        out += "case "
        out += patterns[i]
        out += ":\n"
        out += bi
        out += "pass"
    return out^


def _format_missing_diag_message(
    missing_names: List[String], total_missing: Int
) -> String:
    """Upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:3108-3121."""
    var msg = String("'match' is not exhaustive; missing case")
    if len(missing_names) == 1:
        msg += " for "
    else:
        msg += "s for "
    var n = len(missing_names)
    for i in range(n):
        if i != 0:
            if i + 1 != n or total_missing > n:
                msg += ", "
            elif n == 2:
                msg += " and "
            else:
                msg += ", and "
        msg += "'"
        msg += missing_names[i]
        msg += "'"
    if total_missing > n:
        msg += ", and "
        msg += String(total_missing - n)
        msg += " more"
    return msg^


struct MatchExhaustivenessResult(Copyable, Movable):
    """Outcome of checking exhaustiveness & reachability for one `match`."""

    var is_exhaustive: Bool
    var is_empty: Bool
    var is_too_complex: Bool
    var missing_cases: List[String]
    var missing_patterns: List[String]
    var total_missing_count: Int
    var unreachable_arm_indices: List[Int]
    var fix_it_title: String
    var fix_it_kind: String
    var fix_it_new_text: String
    var diagnostics: List[Diagnostic]

    def __init__(out self):
        self.is_exhaustive = True
        self.is_empty = False
        self.is_too_complex = False
        self.missing_cases = List[String]()
        self.missing_patterns = List[String]()
        self.total_missing_count = 0
        self.unreachable_arm_indices = List[Int]()
        self.fix_it_title = String("")
        self.fix_it_kind = String(MATCH_CODE_ACTION_KIND)
        self.fix_it_new_text = String("")
        self.diagnostics = List[Diagnostic]()


def _unreachable_arm_message(
    covering: MatchCoveringSpace, pattern: MatchPattern
) -> String:
    """Upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:3036-3063."""
    var root_idx = pattern.root
    if root_idx >= 0 and root_idx < len(pattern.nodes):
        ref rn = pattern.nodes[root_idx]
        if rn.kind != MatchPatternKind.OR:
            if (
                covering.kind == MatchCoveringSpaceKind.FINITE_CTORS
                or covering.kind == MatchCoveringSpaceKind.OPEN_CTORS
            ):
                var cname = _strip_leading_dot(rn.text)
                if cname.byte_length() > 0 and _find_str(
                    covering.case_names, cname
                ) >= 0:
                    return String(
                        t"case is unreachable; '{cname}' is already covered by a previous case"
                    )
            elif covering.kind == MatchCoveringSpaceKind.LITERAL_SET:
                if rn.kind == MatchPatternKind.LITERAL and (
                    rn.text == "True"
                    or rn.text == "False"
                    or _looks_like_literal(rn.text)
                ):
                    return String(
                        t"case is unreachable; '{rn.text}' is already covered by a previous case"
                    )
    return String(
        "case is unreachable; previous cases cover every "
        "value of the match subject"
    )


def check_match_exhaustiveness(
    space: PatternSpace,
    cases: List[MatchCaseInput],
    match_span: TextSpan = TextSpan.unknown(),
    match_indent: Int = 4,
    emit_diagnostics: Bool = True,
) -> MatchExhaustivenessResult:
    """Check a `match` statement's exhaustiveness, unreachable arms, and fix-it text.

    # upstream: Mojo/lib/MojoParser/ParserStmts.cpp:2530-2545 (empty match)
    # upstream: Mojo/lib/MojoParser/ExprPatterns.cpp:3050-3146 (exhaustiveness)
    """
    var res = MatchExhaustivenessResult()
    var covering = MatchCoveringSpace.from_pattern_space(space)

    # Empty `match` statement: error + refactor scaffold with every arm.
    if len(cases) == 0:
        res.is_empty = True
        res.is_exhaustive = False
        res.is_too_complex = covering.kind == MatchCoveringSpaceKind.TOO_COMPLEX
        var mpair = covering.missing_case_names(MAX_SUGGESTED_CASES)
        res.missing_cases = mpair[0].copy()
        res.total_missing_count = mpair[1]
        var pats = covering.all_subject_patterns(MAX_SUGGESTED_CASES)
        res.missing_patterns = pats.copy()
        if len(pats) > 0:
            res.fix_it_title = String(MATCH_CODE_ACTION_TITLE)
            res.fix_it_new_text = format_case_arms(
                pats, match_indent, match_indent + 4
            )
        if emit_diagnostics:
            res.diagnostics.append(
                Diagnostic(
                    DiagId.INVALID,
                    Severity.ERROR,
                    String("E_EMPTY_MATCH"),
                    String("'match' statement must have at least one 'case' block"),
                    match_span,
                )
            )
        return res^

    var has_unguarded_wildcard = False
    for i in range(len(cases)):
        if covering.is_fully_covered():
            res.unreachable_arm_indices.append(i)
            if emit_diagnostics:
                var cspan = (
                    cases[i].span.copy()
                    if cases[i].span.file_path.byte_length() > 0
                    else match_span.copy()
                )
                res.diagnostics.append(
                    Diagnostic(
                        DiagId.INVALID,
                        Severity.WARNING,
                        String("W_UNREACHABLE_MATCH_ARM"),
                        String(
                            "case is unreachable; previous cases cover every "
                            "value of the match subject"
                        ),
                        cspan,
                    )
                )
            continue

        # Guarded arms (`case P if cond:`) never cover remaining space.
        if cases[i].has_guard:
            continue

        if cases[i].pattern.is_irrefutable():
            has_unguarded_wildcard = True

        var covered_any = covering.subtract(cases[i].pattern)
        if (
            not covered_any
            and covering.kind != MatchCoveringSpaceKind.TOO_COMPLEX
        ):
            res.unreachable_arm_indices.append(i)
            if emit_diagnostics:
                var cspan = (
                    cases[i].span.copy()
                    if cases[i].span.file_path.byte_length() > 0
                    else match_span.copy()
                )
                res.diagnostics.append(
                    Diagnostic(
                        DiagId.INVALID,
                        Severity.WARNING,
                        String("W_UNREACHABLE_MATCH_ARM"),
                        _unreachable_arm_message(covering, cases[i].pattern),
                        cspan,
                    )
                )

    var last_case_indent = cases[len(cases) - 1].case_indent
    var last_body_indent = cases[len(cases) - 1].body_indent

    if has_unguarded_wildcard or covering.is_fully_covered():
        res.is_exhaustive = True
        return res^

    res.is_exhaustive = False
    if covering.kind == MatchCoveringSpaceKind.TOO_COMPLEX:
        res.is_too_complex = True
        if emit_diagnostics:
            res.diagnostics.append(
                Diagnostic(
                    DiagId.INVALID,
                    Severity.WARNING,
                    String("W_NON_EXHAUSTIVE_MATCH"),
                    String(
                        "'match' is too complex to check for exhaustivity; "
                        "add a '_' case"
                    ),
                    match_span,
                )
            )
        return res^

    if (
        covering.kind == MatchCoveringSpaceKind.OPEN_CTORS
        or covering.kind == MatchCoveringSpaceKind.LITERAL_SET
    ):
        var wild = List[String]()
        wild.append(String("_"))
        res.missing_cases.append(String("_"))
        res.missing_patterns = wild.copy()
        res.total_missing_count = 1
        res.fix_it_title = String(MATCH_CODE_ACTION_TITLE)
        res.fix_it_new_text = format_case_arms(
            wild, last_case_indent, last_body_indent
        )
        if emit_diagnostics:
            res.diagnostics.append(
                Diagnostic(
                    DiagId.INVALID,
                    Severity.WARNING,
                    String("W_NON_EXHAUSTIVE_MATCH"),
                    String("'match' is not exhaustive; add a '_' case"),
                    match_span,
                )
            )
        return res^

    var mpair = covering.missing_case_names(MAX_SUGGESTED_CASES)
    res.missing_cases = mpair[0].copy()
    res.total_missing_count = mpair[1]
    if res.total_missing_count == 0:
        res.is_exhaustive = True
        return res^

    var pats = covering.missing_case_patterns(MAX_SUGGESTED_CASES)
    res.missing_patterns = pats.copy()
    if len(pats) > 0:
        res.fix_it_title = String(MATCH_CODE_ACTION_TITLE)
        res.fix_it_new_text = format_case_arms(
            pats, last_case_indent, last_body_indent
        )
    if emit_diagnostics:
        res.diagnostics.append(
            Diagnostic(
                DiagId.INVALID,
                Severity.WARNING,
                String("W_NON_EXHAUSTIVE_MATCH"),
                _format_missing_diag_message(
                    res.missing_cases, res.total_missing_count
                ),
                match_span,
            )
        )
    return res^


# ===-----------------------------------------------------------------------===#
# Minimal ASCII string helpers (zero external deps)
# ===-----------------------------------------------------------------------===#


def _slice_str(bytes: Span[Byte, _], start: Int, end: Int) -> String:
    if end <= start:
        return String("")
    return String(StringSpan(unsafe_from_utf8=bytes[start:end]))


def _trim_ascii(text: String) -> String:
    var b = text.as_bytes()
    var lo = 0
    var hi = len(b)
    while lo < hi and (
        b[lo] == Byte(ord(" "))
        or b[lo] == Byte(ord("\t"))
        or b[lo] == Byte(ord("\n"))
        or b[lo] == Byte(ord("\r"))
    ):
        lo += 1
    while hi > lo and (
        b[hi - 1] == Byte(ord(" "))
        or b[hi - 1] == Byte(ord("\t"))
        or b[hi - 1] == Byte(ord("\n"))
        or b[hi - 1] == Byte(ord("\r"))
    ):
        hi -= 1
    return _slice_str(b, lo, hi)


def _strip_leading_dot(text: String) -> String:
    var b = text.as_bytes()
    var lo = 1 if (len(b) > 0 and b[0] == Byte(ord("."))) else 0
    var hi = len(b)
    if hi - lo >= 2 and b[lo] == Byte(ord("`")) and b[hi - 1] == Byte(ord("`")):
        lo += 1
        hi -= 1
    if lo == 0 and hi == len(b):
        return text
    return _slice_str(b, lo, hi)


def _find_str(items: List[String], target: String) -> Int:
    for i in range(len(items)):
        if items[i] == target:
            return i
    return -1


def _matching_close_paren(b: Span[Byte, _], open_idx: Int) -> Int:
    var depth = 0
    var in_quote = Byte(0)
    for i in range(open_idx, len(b)):
        var c = b[i]
        if in_quote != Byte(0):
            if c == in_quote and (i == 0 or b[i - 1] != Byte(ord("\\"))):
                in_quote = Byte(0)
            continue
        if c == Byte(ord('"')) or c == Byte(ord("'")):
            in_quote = c
            continue
        if c == Byte(ord("(")):
            depth += 1
        elif c == Byte(ord(")")):
            depth -= 1
            if depth == 0:
                return i
    return -1


def _matching_close_brace(b: Span[Byte, _], open_idx: Int) -> Int:
    var depth = 0
    var in_quote = Byte(0)
    for i in range(open_idx, len(b)):
        var c = b[i]
        if in_quote != Byte(0):
            if c == in_quote and (i == 0 or b[i - 1] != Byte(ord("\\"))):
                in_quote = Byte(0)
            continue
        if c == Byte(ord('"')) or c == Byte(ord("'")):
            in_quote = c
            continue
        if c == Byte(ord("{")):
            depth += 1
        elif c == Byte(ord("}")):
            depth -= 1
            if depth == 0:
                return i
    return -1


def _find_top_level_char(b: Span[Byte, _], target: Byte) -> Int:
    var depth = 0
    var in_quote = Byte(0)
    for i in range(len(b)):
        var c = b[i]
        if in_quote != Byte(0):
            if c == in_quote and (i == 0 or b[i - 1] != Byte(ord("\\"))):
                in_quote = Byte(0)
            continue
        if c == Byte(ord('"')) or c == Byte(ord("'")):
            in_quote = c
            continue
        if depth == 0 and c == target:
            return i
        if c == Byte(ord("(")) or c == Byte(ord("[")) or c == Byte(ord("{")):
            depth += 1
        elif c == Byte(ord(")")) or c == Byte(ord("]")) or c == Byte(ord("}")):
            if depth > 0:
                depth -= 1
    return -1


def _last_char(b: Span[Byte, _], target: Byte) -> Int:
    for i in range(len(b) - 1, -1, -1):
        if b[i] == target:
            return i
    return -1


def _split_top_level(text: String, sep: Byte) -> List[String]:
    var out = List[String]()
    var b = text.as_bytes()
    var depth = 0
    var start = 0
    var in_quote = Byte(0)
    for i in range(len(b)):
        var c = b[i]
        if in_quote != Byte(0):
            if c == in_quote and (i == 0 or b[i - 1] != Byte(ord("\\"))):
                in_quote = Byte(0)
            continue
        if c == Byte(ord('"')) or c == Byte(ord("'")):
            in_quote = c
            continue
        if c == Byte(ord("(")) or c == Byte(ord("[")) or c == Byte(ord("{")):
            depth += 1
        elif c == Byte(ord(")")) or c == Byte(ord("]")) or c == Byte(ord("}")):
            if depth > 0:
                depth -= 1
        elif depth == 0 and c == sep:
            out.append(_trim_ascii(_slice_str(b, start, i)))
            start = i + 1
    out.append(_trim_ascii(_slice_str(b, start, len(b))))
    return out^


def _looks_like_literal(text: String) -> Bool:
    var b = text.as_bytes()
    if len(b) == 0:
        return False
    var c0 = b[0]
    if c0 == Byte(ord('"')) or c0 == Byte(ord("'")):
        return True
    if c0 >= Byte(ord("0")) and c0 <= Byte(ord("9")):
        return True
    if (c0 == Byte(ord("-")) or c0 == Byte(ord("+"))) and len(b) > 1:
        if b[1] >= Byte(ord("0")) and b[1] <= Byte(ord("9")):
            return True
    return False


def _is_ident_byte_ms(c: Byte) -> Bool:
    return (
        (c >= Byte(ord("a")) and c <= Byte(ord("z")))
        or (c >= Byte(ord("A")) and c <= Byte(ord("Z")))
        or (c >= Byte(ord("0")) and c <= Byte(ord("9")))
        or c == Byte(ord("_"))
    )


def _is_ws_byte_ms(c: Byte) -> Bool:
    return (
        c == Byte(ord(" "))
        or c == Byte(ord("\t"))
        or c == Byte(ord("\n"))
        or c == Byte(ord("\r"))
    )


def _is_plain_ident_ms(text: String) -> Bool:
    var b = text.as_bytes()
    if len(b) == 0:
        return False
    if b[0] >= Byte(ord("0")) and b[0] <= Byte(ord("9")):
        return False
    for i in range(len(b)):
        if not _is_ident_byte_ms(b[i]):
            return False
    return True


def _is_dotted_ident_ms(text: String) -> Bool:
    var b = text.as_bytes()
    var n = len(b)
    if n == 0:
        return False
    var seg_start = 0
    if b[0] == Byte(ord(".")):
        seg_start = 1
        if seg_start >= n:
            return False
    var i = seg_start
    while i < n:
        if b[i] == Byte(ord(".")):
            if i == seg_start or i + 1 >= n:
                return False
            seg_start = i + 1
        elif not _is_ident_byte_ms(b[i]):
            return False
        elif i == seg_start and b[i] >= Byte(ord("0")) and b[i] <= Byte(ord("9")):
            return False
        i += 1
    return True


def _strip_leading_bind_kw(text: String) -> String:
    var cur = text
    while True:
        var b = cur.as_bytes()
        var n = len(b)
        if n >= 4 and _slice_str(b, 0, 3) == "var" and _is_ws_byte_ms(b[3]):
            cur = _trim_ascii(_slice_str(b, 3, n))
            continue
        if n >= 4 and _slice_str(b, 0, 3) == "ref":
            if _is_ws_byte_ms(b[3]):
                cur = _trim_ascii(_slice_str(b, 3, n))
                continue
            if b[3] == Byte(ord("[")):
                var depth = 0
                var close_i = -1
                for j in range(3, n):
                    if b[j] == Byte(ord("[")):
                        depth += 1
                    elif b[j] == Byte(ord("]")):
                        depth -= 1
                        if depth == 0:
                            close_i = j
                            break
                if close_i > 3 and close_i + 1 < n and _is_ws_byte_ms(b[close_i + 1]):
                    cur = _trim_ascii(_slice_str(b, close_i + 1, n))
                    continue
        break
    return cur^


def _strip_trailing_as(text: String) -> String:
    var b = text.as_bytes()
    var n = len(b)
    var depth = 0
    var in_quote = Byte(0)
    var last_as = -1
    var i = 0
    while i < n:
        var c = b[i]
        if in_quote != Byte(0):
            if c == in_quote and (i == 0 or b[i - 1] != Byte(ord("\\"))):
                in_quote = Byte(0)
            i += 1
            continue
        if c == Byte(ord('"')) or c == Byte(ord("'")):
            in_quote = c
            i += 1
            continue
        if c == Byte(ord("(")) or c == Byte(ord("[")) or c == Byte(ord("{")):
            depth += 1
            i += 1
            continue
        if c == Byte(ord(")")) or c == Byte(ord("]")) or c == Byte(ord("}")):
            if depth > 0:
                depth -= 1
            i += 1
            continue
        if (
            depth == 0
            and i + 3 < n
            and c == Byte(ord("a"))
            and b[i + 1] == Byte(ord("s"))
            and i > 0
            and (_is_ws_byte_ms(b[i - 1]) or b[i - 1] == Byte(ord(")")))
            and _is_ws_byte_ms(b[i + 2])
        ):
            last_as = i
        i += 1
    if last_as > 0:
        var rhs = _trim_ascii(_slice_str(b, last_as + 2, n))
        if _is_plain_ident_ms(rhs):
            return _trim_ascii(_slice_str(b, 0, last_as))
    return text
