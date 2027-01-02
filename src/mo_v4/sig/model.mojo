"""Canonical signature and struct layout models for `mo_v4.sig`.

# upstream: Mojo/lib/MojoParser/Signatures.h
# upstream: Mojo/lib/MojoParser/SignatureModel.cpp
"""

from std.collections import List
from std.hash import Hasher

from mo_v4.base import DeclId, TypeId
from mo_v4.core_ir import ArgConvention, CoreDeclKind


# ===-----------------------------------------------------------------------===#
# Passing / Variadic / Convention / Synthesis enums
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/Signatures.h:KWArgHandling
# upstream: Mojo/lib/KGENDialect/KGENPogUtils.cpp:PassingKindPrinter
@fieldwise_init
struct PassingKind(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Parameter/argument passing discipline matching MLIR `KGEN::PassingKind`."""

    var code: UInt8

    comptime POS_ONLY = Self(0)
    comptime POS_OR_KW = Self(1)
    comptime KW_ONLY = Self(2)
    comptime INFERRED = Self(3)
    comptime IMPLICIT = Self(4)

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
            return "pos"
        if self.code == 1:
            return "pos_or_kw"
        if self.code == 2:
            return "kw"
        if self.code == 3:
            return "inferred"
        if self.code == 4:
            return "implicit"
        return "pos_or_kw"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:prependVariadicIdentifiers
@fieldwise_init
struct VariadicKind(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Variadic marker matching MLIR `KGEN::VariadicKind`."""

    var code: UInt8

    comptime NONE = Self(0)
    comptime POS_VARARG = Self(1)
    comptime PACK_VARARG = Self(2)
    comptime KW_VARARG = Self(3)

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.code == other.code

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.code != other.code

    def __hash__[H: Hasher](self, mut hasher: H):
        self.code.__hash__(hasher)

    @always_inline
    def is_variadic(self) -> Bool:
        return self.code != 0

    def as_str(self) -> StaticString:
        if self.code == 1:
            return "pos_vararg"
        if self.code == 2:
            return "pack_vararg"
        if self.code == 3:
            return "kw_vararg"
        return "none"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:processRegisterPassableDecorator
@fieldwise_init
struct StructConvention(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Struct/enum/union value-passing convention matching `LIT::TypeConvention`."""

    var code: UInt8

    comptime MEMORY_ONLY = Self(0)
    comptime REGISTER_PASSABLE = Self(1)
    comptime REGISTER_PASSABLE_TRIVIAL = Self(2)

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
            return "memory_only"
        if self.code == 1:
            return "register_passable"
        if self.code == 2:
            return "register_passable_trivial"
        return "memory_only"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# upstream: Mojo/lib/MojoParser/StructEmitter.cpp
@fieldwise_init
struct SynthesizedMethodKind(
    Copyable,
    Equatable,
    Hashable,
    ImplicitlyCopyable,
    Movable,
    TrivialRegisterPassable,
    Writable,
):
    """Kind of compiler-synthesized struct lifecycle/initializer method."""

    var code: UInt8

    comptime FIELDWISE_INIT = Self(0)
    comptime DEFAULT_INIT = Self(1)
    comptime COPYINIT = Self(2)
    comptime MOVEINIT = Self(3)
    comptime DEINIT = Self(4)

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.code == other.code

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.code != other.code

    def __hash__[H: Hasher](self, mut hasher: H):
        self.code.__hash__(hasher)

    def method_name(self) -> StaticString:
        if self.code == 0 or self.code == 1:
            return "__init__"
        if self.code == 2:
            return "__copyinit__"
        if self.code == 3:
            return "__moveinit__"
        if self.code == 4:
            return "__deinit__"
        return "__init__"

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "@fieldwise_init"
        if self.code == 1:
            return "default __init__"
        if self.code == 2:
            return "__copyinit__"
        if self.code == 3:
            return "__moveinit__"
        if self.code == 4:
            return "__deinit__"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# upstream: Mojo/lib/MojoParser/Signatures.h:ParsedOriginAccess::Kind
comptime ACCESS_NONE: UInt8 = 0
comptime ACCESS_IMMUTABLE: UInt8 = 1
comptime ACCESS_MUTABLE: UInt8 = 2
comptime ACCESS_NONE_SPEC: UInt8 = 3
comptime ACCESS_STRING: UInt8 = 4

# upstream: Mojo/lib/MojoParser/Signatures.h:CallingConvention
comptime ABI_MOJO: UInt8 = 0
comptime ABI_C: UInt8 = 1

# upstream: Mojo/lib/MojoParser/Signatures.h:ClosureConvention
comptime CLOSURE_CONV_NONE: UInt8 = 0
comptime CLOSURE_CONV_IMM: UInt8 = 1
comptime CLOSURE_CONV_MUT: UInt8 = 2
comptime CLOSURE_CONV_DEINIT: UInt8 = 3

# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:NestedOriginAccessKind
comptime NESTED_ORIGINS_UNRESTRICTED: UInt8 = 0
comptime NESTED_ORIGINS_READ_ONLY: UInt8 = 1
comptime NESTED_ORIGINS_READ_NONE: UInt8 = 2


# ===-----------------------------------------------------------------------===#
# Signature components
# ===-----------------------------------------------------------------------===#


struct TraitBoundSig(Copyable, Movable):
    """Single resolved trait conformance bound attached to a parameter."""

    var name: String
    var path: String
    var type_id: TypeId
    var trait_decl: DeclId

    def __init__(
        out self,
        name: String,
        path: String = "",
        type_id: TypeId = TypeId.INVALID,
        trait_decl: DeclId = DeclId.INVALID,
    ):
        self.name = name
        self.path = path
        self.type_id = type_id
        self.trait_decl = trait_decl

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.path = copy.path
        self.type_id = copy.type_id
        self.trait_decl = copy.trait_decl


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:RenderedParameter
struct ParamSig(Copyable, Movable):
    """Compile-time parameter in a function, struct, trait, or alias signature."""

    var name: String
    var type_name: String
    var type_id: TypeId
    var default_expr: String
    var convention: ArgConvention
    var passing_kind: PassingKind
    var variadic_kind: VariadicKind
    var is_inferred: Bool
    var is_variadic: Bool
    var is_synthetic: Bool
    var is_origin: Bool
    var traits: List[TraitBoundSig]

    def __init__(
        out self,
        name: String,
        type_name: String = "",
        type_id: TypeId = TypeId.INVALID,
        default_expr: String = "",
        convention: ArgConvention = ArgConvention.READ,
        passing_kind: PassingKind = PassingKind.POS_OR_KW,
        variadic_kind: VariadicKind = VariadicKind.NONE,
        is_inferred: Bool = False,
        is_variadic: Bool = False,
        is_synthetic: Bool = False,
        is_origin: Bool = False,
    ):
        self.name = name
        self.type_name = type_name
        self.type_id = type_id
        self.default_expr = default_expr
        self.convention = convention
        self.passing_kind = passing_kind
        self.variadic_kind = variadic_kind
        self.is_inferred = is_inferred or passing_kind == PassingKind.INFERRED
        self.is_variadic = is_variadic or variadic_kind.is_variadic()
        self.is_synthetic = is_synthetic
        self.is_origin = is_origin
        self.traits = List[TraitBoundSig]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.type_name = copy.type_name
        self.type_id = copy.type_id
        self.default_expr = copy.default_expr
        self.convention = copy.convention
        self.passing_kind = copy.passing_kind
        self.variadic_kind = copy.variadic_kind
        self.is_inferred = copy.is_inferred
        self.is_variadic = copy.is_variadic
        self.is_synthetic = copy.is_synthetic
        self.is_origin = copy.is_origin
        self.traits = copy.traits.copy()


# upstream: Mojo/lib/MojoParser/SignatureModel.cpp:RenderedArgument
struct ArgSig(Copyable, Movable):
    """Runtime argument in a function or method signature."""

    var name: String
    var type_name: String
    var type_id: TypeId
    var default_expr: String
    var convention: ArgConvention
    var ref_prefix: String
    var passing_kind: PassingKind
    var variadic_kind: VariadicKind
    var is_variadic: Bool
    var is_self: Bool
    var is_synthetic: Bool
    var has_explicit_conv: Bool

    def __init__(
        out self,
        name: String,
        type_name: String = "",
        type_id: TypeId = TypeId.INVALID,
        default_expr: String = "",
        convention: ArgConvention = ArgConvention.READ,
        ref_prefix: String = "",
        passing_kind: PassingKind = PassingKind.POS_OR_KW,
        variadic_kind: VariadicKind = VariadicKind.NONE,
        is_variadic: Bool = False,
        is_self: Bool = False,
        is_synthetic: Bool = False,
        has_explicit_conv: Bool = True,
    ):
        self.name = name
        self.type_name = type_name
        self.type_id = type_id
        self.default_expr = default_expr
        self.convention = convention
        self.ref_prefix = ref_prefix
        self.passing_kind = passing_kind
        self.variadic_kind = variadic_kind
        self.is_variadic = is_variadic or variadic_kind.is_variadic()
        self.is_self = is_self
        self.is_synthetic = is_synthetic
        self.has_explicit_conv = has_explicit_conv

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.type_name = copy.type_name
        self.type_id = copy.type_id
        self.default_expr = copy.default_expr
        self.convention = copy.convention
        self.ref_prefix = copy.ref_prefix
        self.passing_kind = copy.passing_kind
        self.variadic_kind = copy.variadic_kind
        self.is_variadic = copy.is_variadic
        self.is_self = copy.is_self
        self.is_synthetic = copy.is_synthetic
        self.has_explicit_conv = copy.has_explicit_conv


struct FieldSig(Copyable, Movable):
    """Struct, trait, enum, or union field metadata."""

    var name: String
    var type_name: String
    var type_id: TypeId
    var index: UInt32
    var has_default: Bool
    var default_expr: String
    var is_var: Bool
    var is_comptime: Bool
    var is_implicit: Bool
    var is_public: Bool
    var is_synthetic: Bool

    def __init__(
        out self,
        name: String,
        type_name: String = "",
        index: UInt32 = UInt32(0),
        type_id: TypeId = TypeId.INVALID,
        has_default: Bool = False,
        default_expr: String = "",
        is_var: Bool = True,
        is_comptime: Bool = False,
        is_implicit: Bool = False,
        is_public: Bool = True,
        is_synthetic: Bool = False,
    ):
        self.name = name
        self.type_name = type_name
        self.type_id = type_id
        self.index = index
        self.has_default = has_default or default_expr.byte_length() > 0
        self.default_expr = default_expr
        self.is_var = is_var
        self.is_comptime = is_comptime
        self.is_implicit = is_implicit
        self.is_public = is_public
        self.is_synthetic = is_synthetic

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.type_name = copy.type_name
        self.type_id = copy.type_id
        self.index = copy.index
        self.has_default = copy.has_default
        self.default_expr = copy.default_expr
        self.is_var = copy.is_var
        self.is_comptime = copy.is_comptime
        self.is_implicit = copy.is_implicit
        self.is_public = copy.is_public
        self.is_synthetic = copy.is_synthetic


# upstream: Mojo/lib/MojoParser/Signatures.h:ParsedConstraint
struct WhereClauseSig(Copyable, Movable):
    """Trailing `where` constraint clause with optional `else "message"` or `(cond, "message")`."""

    var text: String
    var message: String
    var is_conforms_to: Bool
    var subject_name: String
    var trait_name: String
    var span_start: UInt32
    var span_end: UInt32
    var has_message: Bool
    var orig_text: String

    def __init__(
        out self,
        text: String,
        message: String = "",
        is_conforms_to: Bool = False,
        subject_name: String = "",
        trait_name: String = "",
        span_start: UInt32 = UInt32(0),
        span_end: UInt32 = UInt32(0),
        has_message: Bool = False,
        orig_text: String = "",
    ):
        self.text = text
        self.message = message
        self.is_conforms_to = is_conforms_to
        self.subject_name = subject_name
        self.trait_name = trait_name
        self.span_start = span_start
        self.span_end = span_end
        self.has_message = has_message or message.byte_length() > 0
        self.orig_text = orig_text if orig_text.byte_length() > 0 else text

    def __init__(out self, *, copy: Self):
        self.text = copy.text
        self.message = copy.message
        self.is_conforms_to = copy.is_conforms_to
        self.subject_name = copy.subject_name
        self.trait_name = copy.trait_name
        self.span_start = copy.span_start
        self.span_end = copy.span_end
        self.has_message = copy.has_message
        self.orig_text = copy.orig_text


# upstream: Mojo/lib/MojoParser/Signatures.h:ParsedOriginAccess
struct AccessSig(Copyable, Movable):
    """Single entry in an experimental `__accesses(...)` signature clause."""

    var kind: UInt8
    var origin_name: String

    def __init__(out self, kind: UInt8, origin_name: String):
        self.kind = kind
        self.origin_name = origin_name

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.origin_name = copy.origin_name

    def as_str(self) -> String:
        if self.kind == ACCESS_IMMUTABLE:
            return String("read ", self.origin_name)
        if self.kind == ACCESS_MUTABLE:
            return String("mut ", self.origin_name)
        return self.origin_name

    def upstream_str(self) -> String:
        """Format access specifier matching upstream ASTPrinter (`imm`/`mut`/`none`/quoted)."""
        if self.kind == ACCESS_IMMUTABLE:
            return String("imm ", self.origin_name)
        if self.kind == ACCESS_MUTABLE:
            return String("mut ", self.origin_name)
        if self.kind == ACCESS_NONE_SPEC:
            return String("none ", self.origin_name)
        if self.kind == ACCESS_STRING:
            return self.origin_name
        return self.origin_name


# ===-----------------------------------------------------------------------===#
# Complete declaration signature & struct layout
# ===-----------------------------------------------------------------------===#


# upstream: Mojo/lib/MojoParser/DeclSignaturePrinter.cpp:synthesizeDeclSignature
struct DeclSignature(Copyable, Movable):
    """Unified signature model for functions, structs, traits, enums, unions, aliases, and fields."""

    var decl_id: DeclId
    var kind: CoreDeclKind
    var name: String
    var qualified_name: String
    var owner_name: String
    var params: List[ParamSig]
    var args: List[ArgSig]
    var return_type: String
    var return_type_id: TypeId
    var has_explicit_return: Bool
    var raises: Bool
    var raises_type: String
    var raises_type_id: TypeId
    var where_clauses: List[WhereClauseSig]
    var accesses: List[AccessSig]
    var alias_type: String
    var alias_value: String
    var is_static: Bool
    var is_async: Bool
    var is_implicit_conversion: Bool
    var is_method: Bool
    var is_init: Bool
    var is_synthetic: Bool
    var is_deprecated: Bool
    var is_stability_tracked: Bool
    var is_stable: Bool
    var deprecated_message: String
    var since_version: String
    var is_unavailable: Bool
    var unavailable_reason: String
    var deprecated_replacement: String
    var unavailable_replacement: String
    var has_doc_hidden: Bool
    var stable_since: String
    var decl_file_path: String
    var decl_byte_offset: UInt32
    var decl_byte_len: UInt32
    var package_name: String
    var has_out_self_result: Bool
    var is_thin: Bool
    var abi_kind: UInt8
    var closure_convention: UInt8
    var nested_origin_access: UInt8
    var has_capturing: Bool
    var has_escaping: Bool
    var capture_list: String
    var is_enum_case: Bool

    def __init__(
        out self,
        name: String,
        kind: CoreDeclKind = CoreDeclKind.FN,
        decl_id: DeclId = DeclId.INVALID,
        qualified_name: String = "",
        owner_name: String = "",
    ):
        self.decl_id = decl_id
        self.kind = kind
        self.name = name
        self.qualified_name = qualified_name
        self.owner_name = owner_name
        self.params = List[ParamSig]()
        self.args = List[ArgSig]()
        self.return_type = String("")
        self.return_type_id = TypeId.INVALID
        self.has_explicit_return = False
        self.raises = False
        self.raises_type = String("")
        self.raises_type_id = TypeId.INVALID
        self.where_clauses = List[WhereClauseSig]()
        self.accesses = List[AccessSig]()
        self.alias_type = String("")
        self.alias_value = String("")
        self.is_static = False
        self.is_async = False
        self.is_implicit_conversion = False
        self.is_method = False
        self.is_init = name == "__init__"
        self.is_synthetic = False
        self.is_deprecated = False
        self.is_stability_tracked = False
        self.is_stable = False
        self.deprecated_message = String("")
        self.since_version = String("")
        self.is_unavailable = False
        self.unavailable_reason = String("")
        self.deprecated_replacement = String("")
        self.unavailable_replacement = String("")
        self.has_doc_hidden = False
        self.stable_since = String("")
        self.decl_file_path = String("")
        self.decl_byte_offset = UInt32(0)
        self.decl_byte_len = UInt32(0)
        self.package_name = String("")
        self.has_out_self_result = False
        self.is_thin = False
        self.abi_kind = ABI_MOJO
        self.closure_convention = CLOSURE_CONV_NONE
        self.nested_origin_access = NESTED_ORIGINS_UNRESTRICTED
        self.has_capturing = False
        self.has_escaping = False
        self.capture_list = String("")
        self.is_enum_case = False

    def __init__(out self, *, copy: Self):
        self.decl_id = copy.decl_id
        self.kind = copy.kind
        self.name = copy.name
        self.qualified_name = copy.qualified_name
        self.owner_name = copy.owner_name
        self.params = copy.params.copy()
        self.args = copy.args.copy()
        self.return_type = copy.return_type
        self.return_type_id = copy.return_type_id
        self.has_explicit_return = copy.has_explicit_return
        self.raises = copy.raises
        self.raises_type = copy.raises_type
        self.raises_type_id = copy.raises_type_id
        self.where_clauses = copy.where_clauses.copy()
        self.accesses = copy.accesses.copy()
        self.alias_type = copy.alias_type
        self.alias_value = copy.alias_value
        self.is_static = copy.is_static
        self.is_async = copy.is_async
        self.is_implicit_conversion = copy.is_implicit_conversion
        self.is_method = copy.is_method
        self.is_init = copy.is_init
        self.is_synthetic = copy.is_synthetic
        self.is_deprecated = copy.is_deprecated
        self.is_stability_tracked = copy.is_stability_tracked
        self.is_stable = copy.is_stable
        self.deprecated_message = copy.deprecated_message
        self.since_version = copy.since_version
        self.is_unavailable = copy.is_unavailable
        self.unavailable_reason = copy.unavailable_reason
        self.deprecated_replacement = copy.deprecated_replacement
        self.unavailable_replacement = copy.unavailable_replacement
        self.has_doc_hidden = copy.has_doc_hidden
        self.stable_since = copy.stable_since
        self.decl_file_path = copy.decl_file_path
        self.decl_byte_offset = copy.decl_byte_offset
        self.decl_byte_len = copy.decl_byte_len
        self.package_name = copy.package_name
        self.has_out_self_result = copy.has_out_self_result
        self.is_thin = copy.is_thin
        self.abi_kind = copy.abi_kind
        self.closure_convention = copy.closure_convention
        self.nested_origin_access = copy.nested_origin_access
        self.has_capturing = copy.has_capturing
        self.has_escaping = copy.has_escaping
        self.capture_list = copy.capture_list
        self.is_enum_case = copy.is_enum_case


# upstream: Mojo/lib/MojoParser/ASTPrinter.cpp:printFnGeneratorType
# upstream: Mojo/lib/MojoParser/ParamMatcher.cpp:matchFunctionTypes
struct FnTypeSig(Copyable, Movable):
    """Structured function/closure type signature without altering `CoreTypeRecord` layout."""

    var name: String
    var params: List[ParamSig]
    var args: List[ArgSig]
    var return_type: String
    var has_explicit_return: Bool
    var is_ref_result: Bool
    var is_thin: Bool
    var is_async: Bool
    var raises: Bool
    var raises_type: String
    var abi_kind: UInt8
    var closure_convention: UInt8
    var nested_origin_access: UInt8
    var accesses: List[AccessSig]
    var where_clauses: List[WhereClauseSig]
    var has_explicit_capture_list: Bool
    var is_partial: Bool
    var is_closure_trait: Bool
    var is_some_wrapped: Bool
    var has_capturing: Bool
    var has_escaping: Bool
    var has_register_passable: Bool
    var dup_thin: Bool
    var dup_closure_conv: Bool
    var thin_conv_conflict: Bool
    var invalid_closure_conv_kw: String
    var raw_accesses_text: String
    var extra_intersection_traits: List[String]

    def __init__(out self, name: String = ""):
        self.name = name
        self.params = List[ParamSig]()
        self.args = List[ArgSig]()
        self.return_type = String("None")
        self.has_explicit_return = False
        self.is_ref_result = False
        self.is_thin = False
        self.is_async = False
        self.raises = False
        self.raises_type = String("")
        self.abi_kind = ABI_MOJO
        self.closure_convention = CLOSURE_CONV_NONE
        self.nested_origin_access = NESTED_ORIGINS_UNRESTRICTED
        self.accesses = List[AccessSig]()
        self.where_clauses = List[WhereClauseSig]()
        self.has_explicit_capture_list = False
        self.is_partial = False
        self.is_closure_trait = False
        self.is_some_wrapped = False
        self.has_capturing = False
        self.has_escaping = False
        self.has_register_passable = False
        self.dup_thin = False
        self.dup_closure_conv = False
        self.thin_conv_conflict = False
        self.invalid_closure_conv_kw = String("")
        self.raw_accesses_text = String("")
        self.extra_intersection_traits = List[String]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.params = copy.params.copy()
        self.args = copy.args.copy()
        self.return_type = copy.return_type
        self.has_explicit_return = copy.has_explicit_return
        self.is_ref_result = copy.is_ref_result
        self.is_thin = copy.is_thin
        self.is_async = copy.is_async
        self.raises = copy.raises
        self.raises_type = copy.raises_type
        self.abi_kind = copy.abi_kind
        self.closure_convention = copy.closure_convention
        self.nested_origin_access = copy.nested_origin_access
        self.accesses = copy.accesses.copy()
        self.where_clauses = copy.where_clauses.copy()
        self.has_explicit_capture_list = copy.has_explicit_capture_list
        self.is_partial = copy.is_partial
        self.is_closure_trait = copy.is_closure_trait
        self.is_some_wrapped = copy.is_some_wrapped
        self.has_capturing = copy.has_capturing
        self.has_escaping = copy.has_escaping
        self.has_register_passable = copy.has_register_passable
        self.dup_thin = copy.dup_thin
        self.dup_closure_conv = copy.dup_closure_conv
        self.thin_conv_conflict = copy.thin_conv_conflict
        self.invalid_closure_conv_kw = copy.invalid_closure_conv_kw
        self.raw_accesses_text = copy.raw_accesses_text
        self.extra_intersection_traits = copy.extra_intersection_traits.copy()

    @staticmethod
    def from_decl_signature(
        sig: DeclSignature,
        is_thin: Bool = True,
        include_name: Bool = True,
    ) -> Self:
        var out = Self(sig.name if include_name else String(""))
        out.params = sig.params.copy()
        out.args = sig.args.copy()
        if sig.return_type.byte_length() > 0:
            out.return_type = sig.return_type
        else:
            out.return_type = String("None")
        out.has_explicit_return = sig.has_explicit_return
        out.is_thin = is_thin
        out.is_async = sig.is_async
        out.raises = sig.raises
        out.raises_type = sig.raises_type
        out.abi_kind = sig.abi_kind
        out.closure_convention = sig.closure_convention
        out.nested_origin_access = sig.nested_origin_access
        out.accesses = sig.accesses.copy()
        out.where_clauses = sig.where_clauses.copy()
        out.has_explicit_capture_list = sig.capture_list.byte_length() > 0
        out.is_closure_trait = not is_thin
        out.has_capturing = sig.has_capturing
        out.has_escaping = sig.has_escaping
        return out^


struct ConformanceSummarySig(Copyable, Movable):
    """Trait conformance entry on a struct/enum/union/trait layout."""

    var trait_name: String
    var trait_decl: DeclId
    var trait_path: String
    var condition: String

    def __init__(
        out self,
        trait_name: String,
        trait_decl: DeclId = DeclId.INVALID,
        trait_path: String = "",
        condition: String = "",
    ):
        self.trait_name = trait_name
        self.trait_decl = trait_decl
        self.trait_path = trait_path
        self.condition = condition

    def __init__(out self, *, copy: Self):
        self.trait_name = copy.trait_name
        self.trait_decl = copy.trait_decl
        self.trait_path = copy.trait_path
        self.condition = copy.condition


struct SynthesizedMethodSig(Copyable, Movable):
    """A lifecycle/initializer method synthesized from a struct's fields & decorators."""

    var kind: SynthesizedMethodKind
    var signature: DeclSignature
    var is_implicit: Bool

    def __init__(
        out self,
        kind: SynthesizedMethodKind,
        var signature: DeclSignature,
        is_implicit: Bool = False,
    ):
        self.kind = kind
        self.signature = signature^
        self.is_implicit = is_implicit

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.signature = copy.signature.copy()
        self.is_implicit = copy.is_implicit


# upstream: Mojo/lib/MojoParser/StructEmitter.cpp
# upstream: Mojo/lib/MojoParser/DeclResolution.cpp:StructDecorators
struct StructLayout(Copyable, Movable):
    """Complete field layout, value convention, conformances, and synthesized methods."""

    var decl_id: DeclId
    var kind: CoreDeclKind
    var name: String
    var qualified_name: String
    var params: List[ParamSig]
    var fields: List[FieldSig]
    var convention: StructConvention
    var has_fieldwise_init_decorator: Bool
    var fieldwise_init_implicit: Bool
    var has_explicit_init: Bool
    var has_explicit_copyinit: Bool
    var has_explicit_moveinit: Bool
    var has_explicit_deinit: Bool
    var is_copyable: Bool
    var is_movable: Bool
    var is_explicit_destroy: Bool
    var is_transparent_wrapper: Bool
    var synthesized_methods: List[SynthesizedMethodSig]
    var conformances: List[ConformanceSummarySig]
    var where_clauses: List[WhereClauseSig]

    def __init__(
        out self,
        name: String,
        kind: CoreDeclKind = CoreDeclKind.STRUCT,
        decl_id: DeclId = DeclId.INVALID,
        qualified_name: String = "",
    ):
        self.decl_id = decl_id
        self.kind = kind
        self.name = name
        self.qualified_name = qualified_name
        self.params = List[ParamSig]()
        self.fields = List[FieldSig]()
        self.convention = StructConvention.MEMORY_ONLY
        self.has_fieldwise_init_decorator = False
        self.fieldwise_init_implicit = False
        self.has_explicit_init = False
        self.has_explicit_copyinit = False
        self.has_explicit_moveinit = False
        self.has_explicit_deinit = False
        self.is_copyable = False
        self.is_movable = False
        self.is_explicit_destroy = False
        self.is_transparent_wrapper = False
        self.synthesized_methods = List[SynthesizedMethodSig]()
        self.conformances = List[ConformanceSummarySig]()
        self.where_clauses = List[WhereClauseSig]()

    def __init__(out self, *, copy: Self):
        self.decl_id = copy.decl_id
        self.kind = copy.kind
        self.name = copy.name
        self.qualified_name = copy.qualified_name
        self.params = copy.params.copy()
        self.fields = copy.fields.copy()
        self.convention = copy.convention
        self.has_fieldwise_init_decorator = copy.has_fieldwise_init_decorator
        self.fieldwise_init_implicit = copy.fieldwise_init_implicit
        self.has_explicit_init = copy.has_explicit_init
        self.has_explicit_copyinit = copy.has_explicit_copyinit
        self.has_explicit_moveinit = copy.has_explicit_moveinit
        self.has_explicit_deinit = copy.has_explicit_deinit
        self.is_copyable = copy.is_copyable
        self.is_movable = copy.is_movable
        self.is_explicit_destroy = copy.is_explicit_destroy
        self.is_transparent_wrapper = copy.is_transparent_wrapper
        self.synthesized_methods = copy.synthesized_methods.copy()
        self.conformances = copy.conformances.copy()
        self.where_clauses = copy.where_clauses.copy()

    def has_synthesized(self, kind: SynthesizedMethodKind) -> Bool:
        for i in range(len(self.synthesized_methods)):
            if self.synthesized_methods[i].kind == kind:
                return True
        return False

    def conforms_to(self, trait_name: StringSpan[_]) -> Bool:
        var target = trait_name.as_bytes()
        for i in range(len(self.conformances)):
            if self.conformances[i].trait_name.as_bytes() == target:
                return True
        return False
