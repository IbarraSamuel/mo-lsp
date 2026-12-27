# 06 — Trait System, Witness Dispatch, Conditional Conformances & `__extension` Blocks

> **v4 Package Mapping Note:** In `mo-lsp` v4 (legacy `src/mo_check/` removed), nominal trait resolution, `&` compositions, conditional/negated conformances, `where` constraint solving/deferral, and `__extension` blocks live in **`src/mo_v4/sema_traits/`** (`conformance.mojo`, `constraints.mojo`, `constraint_checks.mojo`, `deferral.mojo`), backed by `src/mo_v4/core_ir/types.mojo` and `src/mo_v4/mojoc_base/base_image.mojo` (memoized via `src/mo_v4/query_db/engine.mojo`). Unmarked short module paths in the body prose (e.g., `ir/...`, `sema/...`, `eval/...`) refer to the historical v3 layout superseded by the v4 modules listed above.

This document specifies **Phase 3 (Nominal Trait Resolution, `&` Compositions, Associated Members, `Some[Trait]`, Witness Tables, Conditional/Negated Conformances, and `__extension` Blocks)** of `mo-check`, targeting stable **Mojo `1.3.0`** (`421b1046`). Concrete v4 implementations live in `src/mo_v4/core_ir/types.mojo` and `src/mo_v4/sema_traits/{conformance,constraints,constraint_checks,deferral}.mojo`. All IR IDs and `TriBool` conform to [`01-architecture-and-ir.md`](01-architecture-and-ir.md).

---

## 1. Nominal Trait Model & Arenas (`ir/traits_ir.mojo`, `sema/traits.mojo`)

- **Arenas**: `TraitRefArena` hash-conses `(trait_decl, canonical_param_slice) -> TraitRefId` storing `immediate_parents`, sorted/deduplicated `canonical_ancestors`, and `is_closure_trait`. `ConformanceArena` stores `ConformanceRecord`s (`target_decl`, `ConformanceSpec`, `source_kind` = `struct_decl` | `extension_decl` | `compiler_injected` | `assumption`, lazy `WitnessRecord`s, and an assumption-free `cache`).
- **Strictly Nominal (No Duck Typing)**: Structs must explicitly list `Trait` (or a derived trait / eligible `__extension`) except for compiler-injected conformances.
- **Top-Level Only & Zero Trait Params**: `trait` declarations live at module top-level only and take no `[...]` generic params (using implicit `_Self` + associated `comptime` members).
- **Implicit `AnyType` & Compiler-Injected Defaults**:
  - Every `trait` implicitly inherits `AnyType`; inheriting `RegisterPassable`/`TrivialRegisterPassable` propagates `TypeConvention` onto conforming structs.
  - `struct` injects `AnyType`, `Deinitable`, `Movable`; `enum` additionally injects `Copyable`, `ImplicitlyCopyable`, `RegisterPassable`, `Equatable`, `Hashable`, `TrivialRegisterPassable`, and `std.builtin._enum.__Enum` (`EnumLike`, moved out of prelude in Mojo `1.3.0`; never synthesizes `Writable`); `union` injects `AnyType`, `Deinitable`, `Movable`, and `__Union` (validating payloads against declared/implicit traits).
  - Raw MLIR types (`__mlir_type.*`) delegate conformances to `__MLIRType`.
  - **Self-referential / mutually recursive types (Mojo `1.3.0`)**: Struct fields and union payloads referencing `Self` (e.g., `ArcPointer[Self]`, `List[Self]`) defer conformance verification until signatures settle and synthesize destructors cleanly.
  - **Triviality flags (Mojo `1.3.0`, `102b5144a0`)**: Compiler recognizes `__unsafe_is_trivially_deinitable`, `__unsafe_is_trivially_movable`, and `__unsafe_is_trivially_copyable` (and stdlib predicates `is_trivially_{copyable,movable,deinitable}`); legacy `__del__is_trivial` / `__move_ctor_is_trivial` / `__copy_ctor_is_trivial` are ignored on `.mojo_source` structs.
  - **`@deprecated` / `@unavailable` members**: `@deprecated` (including sibling `use=...` targets) is valid on `def`, types, and `comptime` (`alias_decl`) members; in Mojo `1.3.0`, `@unavailable` is valid ONLY on `def` (rejected on `struct`/`trait`/`comptime` and alongside `@deprecated`/`@stable`). A `@deprecated` method satisfying a trait requirement emits its warning only at direct call sites (never at the struct's conformance list), whereas an `@unavailable` trait witness fails `missing-trait-requirement`.

---

## 2. Inheritance, `&` Composition, Associated Members & Diamond Conflicts

1. **Trait `&` vs. Bitwise `&`**: If both operands evaluate to `PValue.type_val` of `trait_type`, `trait_intersection`, or closure trait `fn_type`, `&` lowers to `TypeKind.trait_intersection`; integer values dispatch `__and__`.
2. **Canonical `&` Reduction (historical pre-v4 `01` §3.2)**: Flattens nested `&`, strips any member implied by another member's `canonical_ancestors` (including implicit `AnyType`, so `{AnyType, Movable, Copyable} -> [Copyable]`), sorts by canonical `TraitRefId`, deduplicates, and collapses 1-element sets directly to `TypeKind.trait_type`.
3. **`<= 1` Closure Trait Rule (`MOCO-4627`)**: At most one closure trait (`def(...) -> ...`) is permitted per `&` composition (e.g., `_MutCall & Movable & Deinitable` is valid; `(def(Int) -> Int) & (def(String) -> String)` emits `closure-trait-composition`).
4. **Associated `comptime` Members**:
   - Uninitialized `comptime Name: Trait` is legal only inside `trait` bodies (`associatedtype` does not exist in Mojo `1.3`). Defaulted `comptime X: Trait = Default` is inherited unless overridden.
   - Associated `comptime` name collisions in `TrA & TrB` must unify canonically.
   - **`MOCO-2068` remediation**: `verify_conformance_member` checks `DeclKind.alias_decl` first, then falls back to matching `DeclKind.param_decl` (`Self.<Name>`) on `DeclSignature.param_decls`.
5. **Required vs. Default Methods & Diamond Conflicts**:
   - Body `...` = required; `pass` or concrete statements = default implementation inherited via synthetic wrappers (`@staticmethod` and `__async def` must match).
   - Two distinct default bodies for the same signature from `T1` and `T2` without an override on `struct S(T1, T2)` emit `diamond-default-conflict` + notes to both trait defaults (**Rule E2**).

---

## 3. `Some[Trait]`, Lazy CALROC Witnesses & `upcast`/`downcast`

1. **`Some[Trait]` & `SomeTypeList[Trait]`**:
   - In `(...)` runtime argument position, `04` §2.3 lifts `Some[Trait]` to an appended `implicit_auto` param `T: Trait`; in `[...]` parameter position, prepends an `infer_only` (`//`) param.
   - `TypeKind.some_trait(inner)` enables member checking against `inner`.
   - **Runtime existential rejection**: `Some[Trait]` or a bare trait as a runtime `var`, struct field, or non-parameterized return emits `existential-not-supported` (`Traits.cpp:1604`); bare trait in parameter position suggests `Some[MyTrait]`.
2. **Lazy CALROC Witness Resolution & Unified `FnWitnessMatcher` (`sema/fn_matching.mojo`)**:
   - Conformances start at `signature` depth with unresolved `WitnessRecord` slots on Phase 2b-finalized immutable `DeclSignature`s (`eval/sig_finalize.mojo`), resolving on demand for `#kgen.get_witness` or during source struct/extension body verification.
   - Method requirements resolve via unified non-generic **`FnWitnessMatcher`** (`sema/fn_matching.mojo`, consolidating `_verify_single_trait_member` & `resolve_conformance_member` after retiring the generic `TraitFnWitnessMatcher` / `StructuralFnWitnessMatcher` / `OverloadFnWitnessMatcher` split in M10) under the conformance's `where` condition installed as assumptions (enforcing `MOCO-4470` raising compatibility and `__accesses` compatibility via `are_fn_access_contracts_compatible`); associated `comptime` requirements validate bound compatibility (`SAVMBCTATBS`, plus associated `Origin` conformance coverage checks under `--strict-generic-exclusivity`); lifecycle special-method signatures are verified.
   - Any failure emits one `missing-trait-requirement` primary error + per-member notes and marks `ConformanceRecord.is_erroneous = True` (**Rule E2**).
3. **`upcast`, `downcast[T, Trait]` & `merge_two_metatype_bounds`**:
   - Parameter-domain `T -> Trait`: `TriBool.yes` -> `UpcastAttr`; `TriBool.unknown` with `DeferredTypingContext` -> `DowncastAttr` + deferred obligation; `TriBool.no` -> `trait-not-implemented` + constraint/`else "..."` notes.
   - `merge_two_metatype_bounds(T1, T2)` (`05` §3) intersects canonical trait sets and fuses conditional `where` constraints via `POC::And` (never dropping conditional traits).

---

## 4. Conditional & Negated Conformances (`sema/traits_cond.mojo`)

1. **Syntax & Restrictions**: Structs/enums/unions accept `Trait where cond [else "msg"]` and `not Trait [else "msg"]` (`ConformanceSpec` with `condition=WhereFalse, is_negated=True`). Rejected on `trait` and `__extension` declarations (`extension-invalid-clause`).
2. **`verify_derived_ancestor_implication`**:
   - Explicit `(Derived, cond_D)` must imply explicit `(Anc, cond_A)` (`derived-ancestor-implication`).
   - If `Anc` is opted out with `not Anc`, emits `negated-trait-contradiction` (`struct Bad(not Movable, Copyable)` fails; `struct Good(not Copyable, Movable)` passes).
3. **`resolve_propagated_constraints`**: Unlisted ancestors receive `True` if any derived path is unconditional, the shared condition if all paths agree, or `diamond-constraint-disagree` if paths disagree.
4. **`Ts.all_conforms_to[Trait]()`**: Lowers to `ParamExprNode.type_conforms_to_trait`, distributed elementwise over `ParamListVal` by `PropositionFold`.
5. **Compiler Gap Fixes** (full ground-truth details in [`docs/PLAN.md`](../PLAN.md#42-moco--remediation-catalog-23-verified-ids) §4.2):
   - **`MOCO-4250`**: Unmapped ancestors (except `AnyType`, always unconditional) inherit the **disjunction** of derived conditions rather than blindly `True`.
   - **`MOCO-4308`**: Union declared trait bounds with `WhereAssumptionSet` `conforms_to` facts.
   - **`MOCO-4525`**: Short-circuit `and`/`or` LHS conformance facts into RHS and skip dead `downcast[T, Trait]`.
   - **`MOCO-3531`**: Apply `WhereAssumptionSet` trait refinements uniformly to `ParamDeclRef` `PValue`s in comptime expressions.
   - **`MOCO-4153`**: Support both mirror traits (`_TileTensorLike`) and direct parameter projection `val.Param` / `T.Param` on refined `StructType`s.

---

## 5. `__extension` Blocks

- **Signature restrictions**: Inherits target struct's generic params automatically; explicit `[params]`, `where`, and `not Trait` are rejected (`extension-invalid-clause`).
- **Member collisions**: Only method-vs-method (`fn_decl` on both sides) may overload; any other collision (field/alias vs method/field/alias) emits `extension-member-conflict` and short-circuits remaining members.
- **Method visibility vs. Orphan Rule (`MOCO-522`)**:
  - *Extension methods (`x.ext_method()`)*: resolved via lexical & imported scope lookup (`"extension:<TargetName>"`).
  - *Extension trait conformances (`conforms_to(S, Tr)`)*: **orphan rule** — collected **only** from `TargetStruct`'s parent scope and `Trait`'s parent scope.

---

## 6. Conformance Caching & Diagnostic Catalog

**Cache Soundness Invariants** (`ConformanceArena.cache`): Consult/populate cache **only** when (1) `not assumptions.has_assumptions()` AND `len(eval_ctx.frames) == 0`, (2) target & extensions are not erroneous, and (3) `verdict != TriBool.unknown`. On cold-path failures, deduplicate `(ConstraintId.span, proposition)`, prioritize `TriBool.no` over `unknown`, and attach `else "..."` notes.

| Code | Primary Condition | Cascade Suppression (**Rules E1–E4**) |
|---|---|---|
| `trait-not-implemented` | Concrete type lacks trait or `where` is `False` | Invalidates calling `OverloadSet`; attaches `else "..."` |
| `missing-trait-requirement` | Struct/extension missing/mismatched trait member | Sets `ConformanceRecord.is_erroneous = True` (**Rule E2**) |
| `diamond-default-conflict` | Conflicting default methods from 2 traits without override | Marks synthetic wrapper erroneous |
| `derived-ancestor-implication` | `Derived where c1` does not imply `Ancestor where c2` | Stops duplicate propagation errors |
| `negated-trait-contradiction` | Derived trait requires an ancestor opted out via `not` | Single primary error + `"opted out here"` note |
| `diamond-constraint-disagree` | Unlisted ancestor reached via disagreeing `where` paths | Requires explicit ancestor listing |
| `extension-invalid-clause` | `__extension` declares `[params]`, `where`, or `not` | **Rule E2** |
| `extension-member-conflict` | `__extension` non-method/field collision with struct | Marks extension member erroneous |
| `closure-trait-composition` | `&` includes $> 1$ closure trait (`MOCO-4627`) | `ErrorType(diag_id)` |
| `existential-not-supported` | `Some[Trait]` / bare trait in runtime `var`/field/return | `reset_for_error` poisoning |
