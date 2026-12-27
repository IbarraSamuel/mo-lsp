# 04 — Parameters, Generics, `where` Constraint Solving & Variadics

> **v4 Package Mapping Note:** In `mo-lsp` v4 (legacy `src/mo_check/` removed), De Bruijn parameter expressions & substitution live in **`src/mo_v4/core_ir/param_expr.mojo`** and **`src/mo_v4/interp/symbolic.mojo`**; signature models & `where` parsing live in **`src/mo_v4/sig/`** (`model.mojo`, `builder.mojo`, `where_parse.mojo`, `printer.mojo`); parameter inference, matching, and persistent inference state live in **`src/mo_v4/sema_infer/`** (`param_inf.mojo`, `param_matcher.mojo`, `state.mojo` — structs `InferenceState`, `ParamBinding`, `MetaVar`, `DeferredObligation`, `MatchOutcome` (`state.mojo:599`), `VerifiedParamBindings` (`state.mojo:1108`), and `InferCallResult` (`param_inf.mojo:132`), mirroring upstream Modular C++ `ParamInf.cpp` / `ParamMatcher.cpp`); and `where` constraint solving/deferral live in **`src/mo_v4/sema_traits/`** (`constraints.mojo`, `constraint_checks.mojo`, `deferral.mojo`) and **`src/mo_v4/sema_expr/where_checks.mojo`**.

This document specifies **Phases 2 & 3 (De Bruijn Parameterization, Passing Kinds, `_`/`...` Auto-Parameterization, `param_inf.mojo`/`param_matcher.mojo` (upstream Modular C++ `ParamInf.cpp` / `ParamMatcher.cpp` semantics), `PropositionFold` / `where` Solving, and `TypeList` / `ParameterList` / `VariadicPack` / `VariadicList`)** of `mo-check`, targeting stable **Mojo `1.3.0`** (`421b1046`). Concrete v4 implementations live in `src/mo_v4/core_ir/param_expr.mojo`, `src/mo_v4/sig/`, `src/mo_v4/interp/symbolic.mojo`, `src/mo_v4/sema_infer/{param_inf,param_matcher,state}.mojo`, `src/mo_v4/sema_traits/{constraints,constraint_checks,deferral}.mojo`, and `src/mo_v4/sema_expr/where_checks.mojo`. All IR IDs and `TriBool` conform to [`01-architecture-and-ir.md`](01-architecture-and-ir.md).

---

## 1. De Bruijn Parameterization & Scope Rules

### 1.1 `ParamIndexRef` vs. `ParamDeclRef`, `QuoteNode` & `IndexParameterReplacer`
1. **Three `ParameterScopeKind` Boundaries**: `TypeSignature` (`struct`/`enum`/`union`/`trait`/`extension` headers), `FnTypeGenerator` (`fn` param lists), and `Generator` (parameterized `comptime` aliases / combinators).
2. **`DCRTODS` Invariant (`ParamDeclRef`)**: `param_decl_ref(DeclId, TypeId)` / `param_decl_type(DeclId)` reference op-declared parameters **strictly within their own declaration body** and never cross a nested generator boundary (canonicalized to `ParamIndexRef(depth, index)` on capture).
3. **`STCHDDDOS` Invariant (`ParamIndexRef`)**: `depth == 0` references the innermost enclosing `ParameterScope`; `depth == k` references the `k`-th outer scope.
4. **`QuoteNode` (`#kgen.quote`)**: Implements `ParameterScopeAttrInterface`: `IndexParameterReplacer` increments `target_depth + 1` on descent so inner `depth == 0` indices stay frozen while outer `depth >= 1` (`Self.T`) indices substitute.
5. **Iterative `O(|V|)` DAG Substitution** (`src/mo_v4/core_ir/param_expr.mojo` + `src/mo_v4/interp/symbolic.mojo`): Uses a single exhaustive heap post-order worklist (`IrRewriteHook`) across both `TypeArena` and `ParamExprStore`, re-interning `SliceSpan` buckets without unbounded recursion or RO/MUT duplication (historical pre-v4 `01` §1.2). *(P0 fix: origin De Bruijn underflow must emit `debruijn-depth-underflow` rather than widening to `any_origin`.)*

### 1.2 Left-to-Right Dependent Scoping, `Self.<param>` & Partial Member Aliases
1. **Left-to-Right Dependent Scoping**: Each `[p_0: T_0, p_1: T_1, ...]` binds immediately so later parameter types, defaults, runtime args, and return types may depend on `p_0 .. p_{k-1}`. Forward references emit `[undeclared-param]`.
2. **`Self.<param>` Qualification**: Struct parameters are unqualified in the struct header (`[...]`, conformances, header `where`) and **must** be qualified `Self.<param>` inside the struct body (else `[param-unqualified-struct]`).
3. **Partial Member Aliases (`Outer[Int].M`)**:
   - Accessing a member alias depending on an unbound parameter of `Outer` emits `[param-unbound-member-alias]`; accessing an unbound struct parameter directly emits `"'<U>' refers to an unbound parameter"`.
   - **Silent Override Remediation (`Outer2[Int].M`, [`PLAN.md`](../PLAN.md#43-non-moco-compiler-format--stdlib-gaps) §4.3)**: Preserves `Outer2`'s bound `Self.T = Int` and defaulted `U = String` when checking `var b4: Outer2[Int].M = ...`, rejecting mismatched initializers with `[type-mismatch]` + portability note instead of Mojo's silent type override.

---

## 2. Passing Kinds, Holes & Auto-Parameterization

### 2.1 Passing Kinds & Single-`*` Rule (`src/mo_v4/sema_infer/param_inf.mojo`)

| Order | Marker | `ParamPassingMode` | Parameter List `[...]` | Runtime Arg List `(...)` |
|---|---|---|---|---|
| 1 | `//` | `infer_only` | Cannot be first; precedes `/` and `*`; inferred or passed **by keyword only** (never positionally). | N/A |
| 1b | *(auto)* | `implicit_auto` | Synthesized for `_` holes in `(...)`; appended at end; **never** user-passable. | Skipped by user operand matching. |
| 2 | `/` | `pos_only` | Cannot be first or follow `*`; preceding params are positional-only. | Same. |
| 3 | *(none)* | `pos_or_kw` | Default zone between `/` (or `//`) and `*`. | Positional or keyword. |
| 4 | `*` / `*Ts` / `*vals` | `kw_only` / `variadic_types` / `variadic_vals` | Bare `*` cannot be last; `*Ts: Trait` or `*vals: Type`; following params are `kw_only`. | Bare `*` or `*args`; **strict single-`*` rule** (`[param-two-star-markers]`). |
| 5 | `**kwargs` | *(rejected in `[...]`)* | Rejected (`"variadic keyword parameters are not supported"`). | Allowed at end of `(...)` only (at most one unpack). |

### 2.2 `StructName` vs. `StructName[]` vs. `S[...](...)` (`ParamBindingMode`)
- **`standard`** (`StructName[]` / type position): fills defaults via `infer_from_defaults()`. Bare `StructName` in concrete type position is rejected even if all params have defaults (`[param-not-concrete]`: `"use '[]' to bind missing parameters"`).
- **`contextual`** (`S[a](...)` / `S[a].m`): leaves inferable slots open to solve from `(...)` call args, then fills defaults.
- **`with_ellipsis`** (`S[a, ...]`): suppresses `infer_from_defaults()`, yields a partial `GeneratorType`/`GeneratorVal`, and requires all arguments after `...` to be passed by keyword (`[param-pos-after-ellipsis]`).

### 2.3 `_` Holes, Dependent Defaults & Auto-Parameterization
1. **Explicit & Nested `_` Holes**: `*_` and `**_` are rejected. Inside `def` signatures (`can_declare_implicit == True`), nested `_` in nominal structs (`Optional[Pointer[Int, _]]`) hoists into implicit signature params (`ParamDeclRef`), whereas `comptime` aliases (`ImmPtr[ImmPtr[T, _], _]`) do not hoist inner `_`.
2. **Partial Specialization with Dependent Defaults (`NestedDeps[_]` -> `GeneratorType`)**: Unbound/symbolic dependent defaults (`b = depends_on_a[a]()`) are wrapped in `QuoteNode(...)`, rebound in fixpoint order across chained dependents, and stored on `ParamInfResult` alongside `deferred_constraints` (`where` clauses referencing unbound slots) so multi-stage specialization (`G1 = Nested3[5, _, _]` -> `G2 = G1[7, _]` -> `G3 = G2[9]`) evaluates newly closed defaults before checking deferred `where` constraints.
3. **Auto-Parameterization (`add_implicit_type_params`)**: Unbound `_` inside `[...]` prepends `infer_only` (`//`) params after existing `//` params; unbound `_` inside `(...)` appends `implicit_auto` params at the end and propagates undischarged body constraints onto the enclosing function.

---

## 3. `param_inf.mojo`, `param_matcher.mojo` (Upstream `ParamInf`/`ParamMatcher`), and `PropositionFold` (`where` Solver)

### 3.1 `param_inf.mojo` 6-Stage Algorithm (Upstream `ParamInf.cpp`, `MOCO-3300` Fix)
Implemented in `src/mo_v4/sema_infer/param_inf.mojo`: runs a fixpoint loop resolving explicit `[...]` bindings and runtime-inferred (`inferFromRVType`) bindings **before** evaluating parameter defaults left-to-right (preventing stale default binding when a later keyword param determines an earlier defaulted param like `store2[val=SIMD[.float32, 4](1.0)]()`).

### 3.2 `param_matcher.mojo` (Upstream `ParamMatcher.cpp`, `src/mo_v4/sema_infer/param_matcher.mojo`)
- **`pre_align_param`**: strips non-dependent alias sugar via `TypeNode.canonical_id`.
- **Rigid symbolics**: `ParamIndexType`/`ParamDeclType` unify only with identical refs, `WhereAssumptionSet` equalities (`MOCO-4355`), or active `InferenceState`/`ParamBinding` slots (upstream `ParamInf.cpp`). `ErrorType(d)` returns `poisoned(d)` (**Rule E3**).
- **Trait upcasts / downcasts**: consults `TraitSolver` under `WhereAssumptionSet` (`MOCO-4308` unioned bounds); strips `Downcast(inner, trait)` when matching.
- **`TraitAlias` classification**: inspects the canonical evaluated `TypeId` (`trait_type` / `trait_intersection` / `type_type`), never syntactic `DeclKind`, so `*Ts: MyTraitAlias` classifies as `variadic_types` (`TypeList`).
- **`SingletonOriginNormalizer` & `ref[...]`**: normalizes `Origin` singleton structs (`origin == origin_of(origin)`) and solves `mut`/`origin` slots from `RefType`/`RefPackType` via zero-mutation `OriginArena.covers_readonly` + `POC::And` mutability subtyping.

### 3.3 `PropositionFold` & `WhereAssumptionSet` (`src/mo_v4/core_ir/param_expr.mojo`, `src/mo_v4/sema_traits/{constraints,constraint_checks}.mojo`, `src/mo_v4/sema_expr/where_checks.mojo`)
One unified Layer-2 engine (historical pre-v4 `01` §1.2) evaluates every `where` proposition to `TriBool` (`yes` = discharged, `no` = violated error + `else "..."` note, `unknown` = deferred if `DeferredTypingContext` active else `"lacking evidence"`):
1. **`MOCO-4308`**: `effective_trait_bound(T) = closure_ancestors(declared_bound(T) ∪ WhereAssumptionSet.trait_bounds[T])`.
2. **Arithmetic `%`, `//`, `ceildiv` & `IntConstraintFact`**: lowers integer `%`, `//`, `ceildiv` to `ParamOpCode`s, folds concrete & algebraic divisibility (`(2 * k) % 2 == 0`), and maintains interval + modular facts (`N > 0 and N != 1` proves `N > 1`; `n % k == 0` proves `n % d == 0` for `d | k`). Non-builtin user functions with symbolic args stay `TriBool.unknown`; concrete args evaluate in Phase 4.
3. **`MOCO-4355`**: Union-find `ParamIdentical` equivalence classes (`where T == Int`) refine unification, implicit conversion, and member lookup.
4. **`MOCO-4525`**: Short-circuit `and`/`or` installs LHS facts (or `not lhs`) into a child `WhereAssumptionSet` for RHS and skips dead `downcast[T, Trait]`.
5. **`MOCO-4110`**: Stack-returned `ErrorPVal(DiagId)` with threaded `WhereAssumptionSet` (`03` §2.1).

---

## 4. `TypeList`, `ParameterList`, `VariadicPack`, and `VariadicList` (`src/mo_v4/interp/symbolic.mojo`, `src/mo_v4/sema_infer/param_matcher.mojo`)

### 4.1 `TypeList` & `ParameterList` Combinators
Both lower to `TypeKind.param_list_type(elem_tid)` inhabited by `PValue.param_list_val(elem_tid, SliceSpan)`. Tracks `_B1PartAtom.used_bind` provenance across pre-resolved children and composite descent. Per Mojo `1.3.0` naming conventions, `TypeList`/`ParameterList` generators use `PascalCase` (`Of`, `Tabulate`, `Splat`, etc.) and `ParameterList.length` replaces `.size` (legacy `.of` / `.tabulate` / `.splat` remain accepted as deprecated aliases).

| Combinator | Lowering / Evaluation Rules |
|---|---|
| `.Of` (legacy `.of`) / `.EmptyOf` | Packs `*Ts`/`*vals` into `PValue.param_list_val`. |
| `.length` / `[idx]` / `.get_span()` | `param_list_size`, bounds-checked `param_list_get` (`[param-list-oob]`), `ConstGlobal` `Span` materialization. |
| `.Tabulate[count, Mapper]` / `.Splat[count, elem]` | `param_list_tabulate` (`count >= 0`); unfolds `Mapper[0..count-1]` when concrete; `MOCO-4635` simplifies `Tabulate[...][i]`. |
| `._concat[*lists]` / `*Ts` unpack | `param_list_concat` / `ParamExprNode.unpacked` inline splicing. |
| `.map` / `.filter_idx` / `.map_to_values` / `.map_to_type` | Tabulation/concat over generator mappers (`//` infers `ToTrait`). |
| `.reduce` / `.reduce_idx` / `.any` / `.all` / `.contains` | Left fold via `param_list_reduce` (empty `.all` = `True`, empty `.any` = `False`). |
| `.reverse` / `.slice[start, end]` | Index-remapped tabulation with `0 <= start <= end <= length`. |
| `.all_conforms_to[Trait]()` | Lowers to `ParamExprNode.type_conforms_to_trait`, distributed elementwise in `PropositionFold`. |

### 4.2 `VariadicList`, `VariadicPack` & `MOCO-5418`
- **`VariadicList`**: Homogeneous runtime variadic args (`*xs: Int`); supports runtime `len(xs)`, `xs[i]`, `for`, `consume_elements`.
- **`VariadicPack`**: Heterogeneous runtime pack (`!lit.ref.pack`, `TypeKind.ref_pack`); compile-time indexed only via `__getitem_param__[ci]` or `comptime for` (runtime `Int` index emits `[variadic-pack-runtime-index]`).
- **`*pack` Unpacking & `MOCO-5418` Remediation**: Calls to `*args: *Ts` may mix positional arguments and multiple unpacked packs (`show("[", *args, "]")`, `show(*args, *args)`); double-unpacking into a `mut` pack (`update(*args, *args)`) or `f(p[0], *p)` fails exclusivity. Pack and tuple elements lower to first-class Layer 4 **`OriginNode.origin_element(pack_origin, elem_idx, mut)`** (`DIALECT_LIT` tag 31, `#lit.origin.element` / `Origin._get_element[index]`) so distinct concrete indices and `WhereAssumptionSet`-proven symbolic indices (`where i != j`) remain disjoint while genuinely aliasing call-site arguments are rejected.

---

## 5. Phase 2/3 Parameter & Variadic Diagnostic Catalog

| Code | Trigger | Recovery (**Rules E1–E4**) |
|---|---|---|
| `param-unqualified-struct` | Bare struct param inside struct body (use `Self.<name>`) | `ErrorType(diag_id)` |
| `param-unbound-member-alias` | `Outer[partial].M` references unbound `Outer` param | `ErrorType` / `ErrorPVal` |
| `param-two-star-markers` | Two `*` markers in one param/arg list | Rejects signature/call |
| `param-not-concrete` | Bare `StructName` in concrete type position (`use '[]'`) | Per-param notes + `ErrorType` |
| `param-pos-after-ellipsis` | Positional arg after `...` | Diagnostic + poison |
| `unsatisfied-where` / `where-violated` | `PropositionFold` returns `TriBool.no` (`sema/` emits `unsatisfied-where`, unified E2E code; `eval/` comptime checks may emit `where-violated`) | Constraint note + `else "..."` msg; **Rule E4** |
| `where-inconclusive` | `PropositionFold` returns `TriBool.unknown` without deferral | `"lacking evidence"` + cause note |
| `variadic-pack-runtime-index` | Runtime `Int` subscript on `VariadicPack` | Suggests `comptime for` / `__getitem_param__` |
| `debruijn-depth-underflow` | Invalid negative De Bruijn shift (types, exprs, and origins) | Error poison (never widen to `any_origin`) |
