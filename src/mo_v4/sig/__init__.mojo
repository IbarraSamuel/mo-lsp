"""Public surface of `mo_v4.sig` — signatures, struct layout synthesis, and exact `DeclSignaturePrinter`."""

from mo_v4.sig.builder import (
    QUERY_KIND_STRUCT_LAYOUT,
    build_decl_signature_from_base_image,
    build_decl_signature_from_cst,
    build_struct_layout_from_base_image,
    build_struct_layout_from_cst,
    decl_signature,
    struct_layout,
    synthesize_struct_methods,
)
from mo_v4.sig.model import (
    ACCESS_IMMUTABLE,
    ACCESS_MUTABLE,
    ACCESS_NONE,
    AccessSig,
    ArgSig,
    ConformanceSummarySig,
    DeclSignature,
    FieldSig,
    ParamSig,
    PassingKind,
    StructConvention,
    StructLayout,
    SynthesizedMethodKind,
    SynthesizedMethodSig,
    TraitBoundSig,
    VariadicKind,
    WhereClauseSig,
)
from mo_v4.sig.printer import (
    is_string_like_type_name,
    is_synthetic_param_sig,
    normalize_default_value,
    print_decl_signature,
    print_struct_summary,
    print_type_name,
    strip_implicit_arg_params,
)
