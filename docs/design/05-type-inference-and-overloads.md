# 05 — Zero-`Unknown` Bidirectional Type Inference, Contextual Typing & Overload Resolution

> **v4 Package Mapping Note:** In `mo-lsp` v4 (legacy `src/mo_check/` removed), expression checking, contextual typing, conversions, closure/match checks, and `TypedBody` output live in **`src/mo_v4/sema_expr/`** (`check_body.mojo`, `conversions.mojo`, `closure_checks.mojo`, `match_checks.mojo`, `typed_body.mojo`); overload fitness, operands, and resolution live in **`src/mo_v4/sema_overload/`** (`fitness.mojo`, `operands.mojo`, `overload_set.mojo`); and persistent `InferenceState` (replacing v3 `SolverTrialToken` undo logs), `ParamBinding`, `MetaVar`, `DeferredObligation`, `MatchOutcome`, `VerifiedParamBindings`, and `InferCallResult` live in **`src/mo_v4/sema_infer/`** (`state.mojo`, `param_inf.mojo`, `param_matcher.mojo` — mirroring upstream Modular C++ `ParamInf.cpp` / `ParamMatcher.cpp`). Workspace span/symbol indices live in `src/mo_v4/engine/indices.mojo`. Unmarked short module paths in the body prose (e.g., `sema/...`) refer to the historical v3 layout superseded by the v4 modules listed above.

This document specifies **Phase 3 (Expression Type Inference, Contextual Propagation, Conversions, Function Subtyping, Overload Resolution, and DAG Unification)** of `mo-check`, targeting stable **Mojo `1.3.0`** (`421b1046`). Concrete implementations live in `src/mo_v4/sema_expr/`, `src/mo_v4/sema_overload/`, and `src/mo_v4/sema_infer/`. All IR contracts follow [`01-architecture-and-ir.md`](01-architecture-and-ir.md).

---

## 1. Bidirectional Engine & Zero-`Unknown` Invariant

Phase 3 runs inside the demand-driven loop interleaved with Phase 2 (lazy decl signatures) and Phase 4 (comptime folding), strictly before Phase 5 (origins/lifetimes). Every non-concrete state belongs to one of the 5 mutually exclusive states in [`01`](01-architecture-and-ir.md) (historical pre-v4 §3.1) (`unresolved_slot`, transient `UValue`, rigid symbolic `ParamIndexType`/`ParamDeclType`/`TypeProjection`, bottom `NeverType`, post-diagnostic `ErrorType(DiagId)`).

**Single-Pass Bidirectional Flow & Concrete `InferHooks` (`src/mo_v4/sema_expr/`)**:
- **`synthesize(ctx, expr) -> AnyValue`**: Evaluates bottom-up without requiring a destination, returning `UValue` (`overload_set`, `initializer_lit`, `inferred_base_attr_ref`, `unresolved_lambda`), `CValue` (concrete/symbolic `TypeId` + `OriginId` + value category), or `error_val(DiagId)`.
- **`check(ctx, expr, dest: ExprDest) -> CValue`**: Threads `ExprDest` (`ExprContext` + target kind: unguided, expected `TypeId`, `unresolved_decl`, `lvalue_target`, etc.) downward into `IfElse`, `Tuple`, `InitializerLit`, `InferredBaseAttrRef`, `Lambda`, `ReturnStmt`, and `VarDecl` initializers, then runs `coerce_to_dest`.
- **`coerce_to_dest`**: Resolves `UValue` against `dest` (or defaults if allowed), materializes nonmaterializable literals on unannotated `unresolved_decl` slots (`IntLiteral -> Int`, `FloatLiteral -> Float64`, `StringLiteral -> String`), checks single-step implicit conversions, and calls `ExprDest.reset_for_error` on failure (**Rule E3**).
- **Concrete `InferHooks` & Immutable Phase 2b Signatures**: Cross-module recursion in v3's `infer_{expr,stmt,calls,attr_sub,common_type,type_eval,uvalue_assign}.mojo` is consolidated in v4's `src/mo_v4/sema_expr/check_body.mojo` and helper modules (`conversions.mojo`, `closure_checks.mojo`, `match_checks.mojo`, `typed_body.mojo`) over immutable `DeclSignature`s produced by `src/mo_v4/sig/`.
- **Persistent `InferenceState` & Retained `TypedBody` (`src/mo_v4/sema_infer/state.mojo`, `src/mo_v4/sema_expr/typed_body.mojo`)**: Historical v3 used mutable `SolverContext` / `SolverTrialToken` undo logs and `FileTypedInfo`; v4 replaces undo logs with immutable `PersistentMap`-backed `InferenceState` and emits `TypedBody` records consumed by `src/mo_v4/lifetimes/` and `src/mo_v4/engine/indices.mojo` (`SpatialSpanIndex`, `FileSymbolIndex`, `WorkspaceMentionIndex`).

---

## 2. Contextual Typing (`InferredBaseAttrRef` & `InitializerUValue`)

### 2.1 `InferredBaseAttrRef` (`.member` Expressions)
Closed AST grammar: `.IDENT`, plus outer calls `.m(...)`, attributes `.m.n`, subscripts `.m[...]`, and parens `(.m)` preserving `InferredBaseAttrRefUValue` upward until `dest` supplies `expected_type` $T$, rewriting only the innermost `.m` to `SyntheticBase(T).m`.

- **Valid downward context sources**: `var`/`ref` annotations, `return` types, positional/keyword call arguments, binary operators (`err.kind() != .interrupted`), typed container literals (`List[Color] = [.red]`), parameter slots (`address_space=.shared`, `abi(.c)`), and `match`/`if case`/`guard case` patterns (including `Optional.some(x)` / `.none` in Mojo `1.3.0`).
- **Missing context / type annotation & completion-safe partial nodes (M11)**: Emits `inferred-member-no-context`; `.Color` in type-annotation position is rejected. On completion-safe partial `foo.<cursor>` (`attr_ref(base, SYM_EMPTY, False)`) and `.<cursor>` (`inferred_attr_ref(SYM_EMPTY, False)`), `sema/infer_{attr_sub,expr,uvalue_assign}.mojo` still synthesize and record the base/expected `TypeId` & `CValue` on `FileTypedInfo` for `LspQueryApi.completion` while suppressing `[undefined-member]` and `[inferred-member-no-context]` cascades.
- **Overloaded callees**: On a single viable candidate, pushes the parameter type into `.member`. On multiple candidates (`ov_take(.only_c2)`), `mo-check` probes each candidate's parameter type — selecting a unique match or emitting `ambiguous-contextual-member` if $\ge 2$ succeed (an intentional improvement over `modular`'s `EC_CallArgValue` limit; see [`PLAN.md`](../PLAN.md#41-preserved-mojo-safety-rules-vs-remediated-compiler-bugs) §4.1).

### 2.2 `InitializerUValue` (`[...]`, `{k: v}`, `{...}`, `a[s:e:st]`)
- **Guided (`expected_type` known)**:
  - `[...]` -> `expected_type.__init__(..., __list_literal__=None)`; `{k: v}` -> `__dict_literal__=None`; `a[s:e:st]` -> `__slice_literal__=None`.
  - `{...}` 4-step probe (`IRValues.cpp:550-596`): (1) any keyword arg -> direct struct `__init__(k=v)`; (2) empty `{}` -> probe `__dict_literal__`; (3) probe `__set_literal__`; (4) fallback plain `__init__(...)` (supporting fieldless `return {}` and braced struct construction).
- **Unguided (`expected_type == INVALID`)**:
  - Non-empty `[...]` -> `Array[CommonT, N]`; `{k: v}` -> `Dict[K, V]`; `{e1, e2}` -> `Set[CommonT]`; `a[s:e]` -> `ContiguousSlice` (no stride) or `Slice`.
  - Empty `[]`, `{}`, or keyed `{a=1}` without context emits `empty-initializer-no-context`.

---

## 3. `IF_EXPR`, Container Tuples, Destructuring & Subscripts

1. **`IF_EXPR` (`a if c else b`, `sema/infer_common_type.mojo`)**:
   - Installs branch `WhereAssumptionSet` scopes for `comptime` conditions; threads `dest` into both arms (or lets a `CValue` sibling resolve a `UValue` arm).
   - **`handle_two_mvalues` runs BEFORE `find_common_type`** (`IREmitter.cpp:1730-1813`): two dominating `MValue` refs of equal element type merge into `ref_type(elem, origin_union(...))` without copying `NonCopy` values.
   - **6-Step `find_common_type` cascade**: (1) canonical equality `unify(T1, T2)`; (2) first-level type expressions -> `merge_two_metatype_bounds` (`06` §3, item 3); (3) `__merge_with__[other_type=...]`; (4) contextual `expected_type` if both convert; (5) asymmetric `@implicit` conversion (both directions = `ambiguous-merge`); (6) `@__nonmaterializable` target bridge. Failure emits `incompatible-conditional-branches`.
   - Rejects unguided `1 if c else None`, `i8 if c else i16`, and rigid `List[T]` vs `List[Int]`; accepts guided `var x: Optional[Int] = 1 if c else None`.
2. **Container-Literal Tuple Exactness**: `return [(1, 2)]` for `-> List[Tuple[Int, Optional[Int]]]` **must be rejected** (`Tuple[Int, Int]` has no element-wise implicit conversion to `Tuple[Int, Optional[Int]]`). Guided `[(1, 1 if c else None)]` and `[(1, Optional(2))]` pass.
3. **Tuple Destructuring & Subscripts**:
   - Verifies RHS is `Tuple`, rejects unpacking parametric `Tuple[*Ts]` (`tuple-unpack-mismatch`), enforces **exact arity** (`(a[0], b[0]) = (1, "ok", 3)` fails), and checks each element against its LHS `ExprDest`.
   - Reads dispatch `__getitem__`; writes dispatch `ref`-returning `__getitem__` (pushing element `ExprDest` into RHS) or `__setitem__`; compile-time subscripts dispatch `__getitem_param__`.

---

## 4. Literals, Closures/Lambdas, `@implicit` & Function Subtyping

1. **Nonmaterializable Literals**: `IntLiteral -> Int`, `FloatLiteral -> Float64`, `StringLiteral -> String` (historical pre-v4 `01` §3.2). Unconstrained `T: AnyType` infers materialized target (`+1` conversion cost); unannotated `var` materializes; `comptime` keeps literal type; method lookup falls back to `nm_target` (except `type_call`/`implicit_convert`); `MetaType` barrier prevents materializing `IntLiteral` as a type value.
2. **Closures & Partially Untyped Lambdas (Mojo `1.3.0`)**:
   - **Nested `def`**: No default capture convention; 0 captures -> `thin` function pointer; capturing runtime vars without explicit `{imm/mut/var/ref ...}` emits `"Could not infer capture convention"`. Legacy `capturing`/`escaping` effects and `@__parameter`/`@parameter`/`@__copy_capture`/`@__move_capture` decorators are errors.
   - **`lambda` (`partially-untyped-lambda.md`)**: Supports unparenthesized & partially/untyped params (`lambda x, y: x + y`, `lambda (x: Int, y): x + y`, `lambda x {y} -> R: e`) via `UValue.unresolved_lambda` (`UnresolvedLambdaInfo`), `ArgConvention.unresolved` / `LoweredArgConvention.unresolved` (`= 13`), and `FnMetadata.effects_unresolved` (`fn_effects & (1 << 10)`). Rejects self-referential untyped params (`E-LAMBDA-SELF-REF-UNTYPED`), skips `PassingKind.implicit` slots, enforces invariant written types and `raises E -> Never` (`+1` pbind) overload ranking, extracts contextual callable types across `fn_type`/`generator_type`/`Some[def]`/closure traits/`[F: def(...)]`/braced `{kw = lambda ...}`/containers, promotes zero-capture lambdas to `thin` (rejecting capture lists against `thin`), and falls back unguided (`E-LAMBDA-UNTYPED-NO-CTX` on untyped params, default `imm` conv, rvalue decay `E-NON-IMPLICITLY-COPYABLE`). Default capture is `imm` when `{...}` is omitted; by-value (`{var^}`) closures conform to `Copyable`/`ImplicitlyCopyable` iff all captures do; capturing closures are rejected in parameter-domain expressions.
   - **Calling conventions & closure traits**: `abi(.c)` / `abi(.mojo)` accepts `CallingConvention` expressions (in addition to `"C"`/`"Mojo"` string literals); closure traits support per-convention modifiers (`def() imm/mut/var -> T`).
3. **Single-Step `@implicit` Conversions**: Upfront filter rejects non-`@implicit` `__init__`; strictly 1-hop (no chaining `T -> S -> U`). Uniform `ParameterList` conversion validates directly against `elem_tid` (`MOCO-2742`).
4. **Function-Type Subtyping (`MOCO-4470` + `__accesses`)**:
   - `thin` converts to `Some[def(...) -> ...]` at `+0` Tier-1 cost (loses to explicit `thin` overload on Tier-4 `num_param_bindings`); non-`thin` cannot convert to `thin`; `is_async` must match.
   - **`raises Never` (`MOCO-4470`)**: Normalize `effective_is_raising = is_raising and error_type != NeverType`. `def() raises Never` and `def()` are zero-cost interconvertible (`+0`); matching non-raising `def()` to `raises E` binds `E = NeverType` at `+0` (or `+1` for concrete non-`Never` error).
   - **Result, argument & `#7918` wider-origin matching**: Result types are covariant (`ref` requires `covers_readonly` + mutability; `ref -> value` decays if `Copyable`; covariant `@implicit` allowed). Argument conventions are contravariant (`imm` satisfies `mut`/`var`/`ref` via thunk); stripped argument types are **invariant**. `#7918` enforces `OriginArena.covers_readonly` on call-result init/assign/return (`sema/{param_helpers,param_inf,param_matcher,overload,overload_helpers,infer_expr}.mojo`), rejecting wider call-result origins while preserving covariant `Span(xs)` interior->container widening and `mut`/`List` invariance.
   - **`__accesses` subtyping (Mojo `1.3.0`, `4d0e1ab549`)**: `are_fn_access_contracts_compatible` (`sema/{solver_ctx,param_helpers,param_matcher,fn_matching,traits}.mojo`) enforces `actual.nested_origin_access >= expected.nested_origin_access` and per-access `covers_readonly` + `a.perm <= e.perm` across function subtyping, structural alignment, zero-cost conversions, and unified `FnWitnessMatcher` trait witness matching (`none -> imm -> mut`, `mut p.x -> mut p`, `ReadNone -> ReadOnly -> Unrestricted`).
5. **Heterogeneous Typed `except` & `#7819` (`sema/{infer_core,infer_stmt}.mojo`)**:
   - Classifies `AstExceptClause` into `ExceptClauseKind.{catch_all_bare, catch_all_bind, typed, legacy_ident}` (emitting `W-PARSE-DEPRECATED-EXCEPT-AS` on `__as` and unbinding type-resolved `legacy_ident` decls).
   - Evaluates ordered `TryRaiseSet` subtraction across clauses (exact, origin-aware `param_matcher.mojo` (upstream `ParamMatcher.cpp`), and 1-hop `@implicit`/`Error` conversions): empty subtraction emits `W-UNREACHABLE-EXCEPT` (suppressing false warnings on unexpanded parametric `comptime for`), catch-all binds unify remaining errors (`E-TRY-ERROR-UNIFY`), escaping remainders propagate to enclosing `try` / `raises E` (`E-UNHANDLED-RAISES`), and `#7819` preserves exact error types across `finally` (no `except`) & bare `raise`.
   - Persists `ResolvedTryInfo` on `Phase3TypedInfo` so Phase 5 constructs exact typed CFG unwind edges and runs `E-TRY-ERROR-ORIGIN-ESCAPE` across all typed and untyped handlers ([`08`](08-value-semantics-and-lifetimes.md) §4.3).

---

## 5. Overload Resolution & Operators (`src/mo_v4/sema_overload/{overload_set,fitness,operands}.mojo`, `src/mo_v4/sema_traits/conformance.mojo`)

Candidate evaluation is decomposed across `overload.mojo`, `overload_cand_state.mojo`, and `overload_cand_return.mojo`, sharing unified non-generic **`FnWitnessMatcher`** (`sema/fn_matching.mojo`) for witness/callable alignment:

1. **4-Tier `OverloadFitness` + 2 Tie-Breakers** (lexicographical; lower wins):
   - Tier 1: `num_implicit_conversions`
   - Tier 2: `num_variadic_args`
   - Tier 3: `num_default_args_used`
   - Tier 4: `num_param_bindings`
   - Tie-breakers: non-generic / more specialized candidate preference, then receiver specificity.
2. **Transactional `DeferredTypingContext` (`MOCO-5244`, Closed in M8)**: Every speculative overload trial runs inside a `SolverTrialToken` + `M4Checkpoint` rollback transaction (`CandidateMatchPlan`) with `DeferredTypingContext` installed and 3-barrier obligation discharge. Exactly 1 `fn_constraint_inconclusive` survivor defers its `where` constraints; $\ge 2$ survivors emit `ambiguous-overload`.
3. **Binary & Reflected Operators**: `a in b` -> `b.__contains__(a)`; arithmetic/bitwise tries `lhs.__op__(rhs)` then `rhs.__rop__(lhs)`; comparisons reflect `< <-> >`, `<= <-> >=`, `== <-> ==`, `!= <-> !=`.
4. **Cascade Suppression**: Poisoned receiver/arg marks `OverloadSet.is_erroneous = True` (**Rule E3**); visible methods failing solely on `where` emit single `unsatisfied-where` (**Rule E4**).

---

## 6. Layer-2 DAG Unification & Cycle-Safe Aliases (`src/mo_v4/sema_infer/{state,param_matcher}.mojo`)

- **Unified `unify_types`**: Fast-paths `lhs == rhs` and `canonical_id` desugaring; returns `False` (never wildcard) on `ErrorType`; consults `m4.unify_memo` **only when `not assumptions.has_assumptions()`** (`O(|V|)` across `Pair[U_511, U_511]`); when `assumptions.has_assumptions()` is `True`, bypasses global memo and evaluates through `WhereAssumptionSet` equivalence classes (`MOCO-4355`).
- **Cycle-Safe Aliases**: `ActiveDeclStack` (historical pre-v4 `01` §7) catches `.mojo` cycles (`recursive-decl-cycle`, Rule E2) while permitting `.mojoc` re-entry.

---

## 7. Phase 3 Diagnostic Catalog

| Code | Primary Condition | Cascade Suppression (**Rules E1–E4**) |
|---|---|---|
| `type-mismatch` | Arg, return, or `var` init incompatible with `ExprDest` | `reset_for_error` poisons target |
| `inferred-member-no-context` | `.member` without contextual `expected_type` | `ErrorType(diag_id)` |
| `ambiguous-contextual-member` | `.member` matches $\ge 2$ overload candidates | `ErrorType(diag_id)` |
| `empty-initializer-no-context` | `[]`, `{}`, `{a=1}` without contextual type | `ErrorType(diag_id)` |
| `incompatible-conditional-branches` | `find_common_type` fails / conflicts | `ErrorType(diag_id)` |
| `tuple-unpack-mismatch` | Arity mismatch or parametric `Tuple[*Ts]` unpack | Poisons unannotated LHS vars |
| `implicit-convert-disallowed` | Target lacks `@implicit` ctor | `ErrorType(diag_id)` |
| `unsatisfied-where` | All visible candidates fail `where` | **Rule E4**: suppresses secondary errors |
| `ambiguous-overload` | $\ge 2$ candidates tie on all tiers / inconclusive | Marks `OverloadSet.is_erroneous` |
| `no-matching-overload` | $\ge 1$ candidate found, all fail signature/type match | Suppressed if `is_erroneous` (**Rule E3**) |
| `recursive-decl-cycle` | `ActiveDeclStack` re-entry in `.mojo` | **Rule E2** decl poisoning |
| `E-LAMBDA-SELF-REF-UNTYPED` / `E-LAMBDA-UNTYPED-NO-CTX` | Self-referential or unguided untyped lambda param | `ErrorType(diag_id)` |
| `W-UNREACHABLE-EXCEPT` / `E-TRY-ERROR-UNIFY` / `E-UNHANDLED-RAISES` | Empty `TryRaiseSet` subtraction, incompatible catch-all merge, or unhandled escaping error | Persists `ResolvedTryInfo` for Phase 5 |
