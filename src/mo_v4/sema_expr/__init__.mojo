"""Public surface of `mo_v4.sema_expr` — bidirectional body checking & CoreIR emission."""

from mo_v4.sema_expr.check_body import (
    CheckBodyOptions,
    check_body,
    check_file_bodies,
)
from mo_v4.sema_expr.conversions import (
    ConversionKind,
    ConversionOutcome,
    ConversionStatus,
    ExprDest,
    ExprDestKind,
    PatternDeclKind,
    can_implicitly_convert,
    can_implicitly_convert_names,
    format_bare_raise_error,
    format_break_outside_loop_error,
    format_cannot_raise_error,
    format_continue_outside_loop_error,
    format_implicit_convert_error,
    format_match_empty_error,
    format_no_attribute_error,
    format_not_subscriptable_error,
    format_raise_outside_error,
    format_return_outside_fn_error,
    format_type_preserving_aliases,
    format_unknown_decl_error,
)
from mo_v4.sema_expr.lint import (
    DecoratorInfo,
    LintConfig,
    check_deprecation_and_warn,
    check_docstring_summary,
    check_unavailable_and_error,
    is_package_opted_into_stability_markers,
    parse_decorators_from_header,
)
from mo_v4.sema_expr.typed_body import (
    BodyRef,
    ExprContext,
    LocalBinding,
    TypedBody,
    TypedExprInfo,
)
