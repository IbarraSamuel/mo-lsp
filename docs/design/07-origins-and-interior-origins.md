# 07 — Origins, `__accesses`, Interior Origins, Subtree Views & Exclusivity

> **v4 Package Mapping Note:** In `mo-lsp` v4 (legacy `src/mo_check/` removed), the two-tier origin representation (`OriginRef`/`OriginTable`) lives in **`src/mo_v4/core_ir/origins.mojo`**; expression-level origin emission/checks live in **`src/mo_v4/sema_expr/{origin_emit,origin_checks}.mojo`**; and flow-sensitive `__accesses(...)`, exclusivity, interior-origin tracking, and lifetime verification live in **`src/mo_v4/lifetimes/`** (`origins.mojo`, `access_contract.mojo`, `exclusivity.mojo`, `interior.mojo`, `check_lifetimes.mojo`, `pipeline.mojo`). Unmarked short module paths in the body prose (e.g., `lifetimes/...`, `sema/...`, `ir/...`, `eval/...`, `loader/...`) refer to the historical v3 layout superseded by the v4 modules listed above.

This document specifies **Phase 5 (Origin Algebra, `__accesses(...)` Access Refinement, Call-Site Exclusivity, and Flow-Sensitive Interior Origin Tracking)** plus Phase 3/4 origin subtyping rules for `mo-check`, targeting stable **Mojo `1.3.0`** (`421b1046`). Concrete v4 implementations live in `src/mo_v4/core_ir/origins.mojo`, `src/mo_v4/sema_expr/{origin_checks,origin_emit}.mojo`, and `src/mo_v4/lifetimes/{origins,access_contract,exclusivity,interior,check_lifetimes,pipeline}.mojo`. Canonical IR definitions live in [`01-architecture-and-ir.md`](01-architecture-and-ir.md) (historical pre-v4 §5; v4: `src/mo_v4/core_ir/origins.mojo`).

---

## 1. Phase 5 Boundary, Builtin Origins & Canonical `OriginArena`

1. **Strictly Post-Pruning & Pre-Erasure (historical pre-v4 `01` §8.1)**: Runs after Phases 2–4 finalize types and prune concrete dead `comptime if`/`match` arms, while unpruned parametric `comptime if` arms remain under their `WhereAssumptionSet` refinements and all `OriginId`s remain intact.
2. **Builtin Origin Types (`std.origin`)**: Resolved strictly from `std.origin` inside `std.mojoc` — never hardcoded in `std.memory`. Mojo `1.3.0` provides `Origin`, `MutOrigin`, `ImmOrigin`, `UnsafeUntrackedOrigin` / `ImmUnsafeUntrackedOrigin` / `MutUnsafeUntrackedOrigin` (preferred aliases for `*UntrackedOrigin`), `UnsafeAnyOrigin` / `ImmAnyOrigin` / `MutAnyOrigin` (deprecating `ImmutAnyOrigin`), `ImmStaticOrigin`, and `OriginSet`.
3. **5-Layer Canonical Algebra (historical pre-v4 `01` §5; v4: `src/mo_v4/core_ir/origins.mojo`)**:
   - Layer 1 `OriginUnion` -> Layer 2 `OriginMutCast` -> Layer 3 `OriginSubtree` -> Layer 4 `OriginField` / **`OriginNode.origin_element`** (`#lit.origin.element<base, index>`, `DIALECT_LIT` tag 31, `Origin._get_element[index]`, `intern_element`, `LITAttrs.cpp:376-400` element absorption `{x, x[0]} -> x` and `{x, x[0].y} -> x` preserving `{x[0], x[1]}` & `{x, x.y}`) / `InteriorOrigin` -> Layer 5 leaves (including **`OriginNode.witness_origin`**, forward-compat `exclusivity-trait-abstraction.md` seam behind `--strict-generic-exclusivity`).
   - **Subtree Absorption (`LITAttrs.cpp:303-338`)**: Strips `origin_mut_cast` before extracting `subtree_bases`: `{x~, x.y.z} -> x~`, `{x~, x.y~} -> x~`, `{x.y~, x.y.z~} -> x.y~`, `{x.y~, x} -> {x, x.y~}`, `{imm x.y, mut x~} -> imm x~`.
   - **`OriginSet` & `OriginSetUnion`**: Preserves per-element `(OriginMutability, OriginId)` for closure captures (`FnMetadata.capture_origins`); collapses via `intern_origin_set_union` when converted to `Origin`.
   - **`SingletonOriginNormalizer`**: Normalizes zero-sized `Origin[mut, _mlir_origin]` struct values to empty `PValue.struct_val` so `origin == origin_of(origin)` in `O(1)`.

---

## 2. Subtyping, Predicates & Unsafe Conversions

1. **Orthogonal Mutability & Coverage (historical pre-v4 `01` §5)**:
   - **Mutability**: `from_mut -> to_mut` holds iff `POC::And(to_mut, from_mut) == to_mut` (`mut -> imm`, `mut -> param(m)`, `param(m) -> imm` pass; `imm -> mut` fails).
   - **Inclusion (`OriginArena.covers_readonly(self, wider, narrower)`)**: Pure zero-mutation structural subsumption stripping mutability across all 5 layers and all 14 `OriginNode` variants (`{a, b}` covers `{a}`, `a~` covers `a.x`/`a["tag"]`, `a` covers `a[0]`/`a[0].y`, `AnyOrigin` covers all, `{a}` covers `{}`).
   - **`StructType` pairwise widening**: Same `DeclId` structs zero-cost convert iff each parameter pair is equal or widens via valid mutability + `covers_readonly` (recursing through `Origin` singletons). 1-hop `@implicit` mutability-drop constructors do not chain with unrelated `AnyOrigin` widening.
   - **Return & init/assignment origin covariance (`7ea945b0e2`, `#7918`)**: Enforces `covers_readonly` and mutability compatibility on returning `ref[o]` and initializing/assigning from call results (rejecting wider call-result origins while preserving covariant `Span(xs)` interior->container widening and `mut`/`List` invariance).
2. **`OriginEq`, `Origin.equals`, `Origin.contains`**:
   - Folds to `True` on canonical equality, `False` when both sides are distinct simple constants (`StaticOrigin`, `ComptimeOrigin`, `UntrackedOrigin`, and projections rooted in them; `AnyOrigin` is *not* a simple constant), otherwise remains symbolic for `PropositionFold`.
   - Valid **only** in `where` clauses; using `o1.equals[o2]` / `o1.contains[o2]` in `comptime if` is enforced once cleanly in Phase 4 (`eval/comptime_cf.mojo` via `pe_contains_origin_eq`), emitting `E-ORIGIN-EQ-COMPTIME-IF`.
3. **`AnyOrigin` Diagnostics**:
   - Struct field exposing `AnyOrigin` without `@__allow_legacy_any_origin_fields` -> hard error `E-ANY-ORIGIN-FIELD`.
   - Closure capturing a type exposing `AnyOrigin` without `@__allow_legacy_any_origin_fields` -> warning `W-ANY-ORIGIN-CAPTURE` + note.
4. **Raw `!lit.ref` Unsafe Conversions (`ExprConversions.cpp:1377-1394`)**:
   - `AnyOrigin -> ConcreteOrigin` emits `W-UNSAFE-ORIGIN-ERASURE` (warning by default; error under `--strict-origins`).
   - `ComptimeOrigin -> ImmStaticOrigin` emits `W-COMPTIME-STATIC-COERCION` (warning by default; error under `--strict-origins`).

---

## 3. `__accesses(...)` Origin Access Refinement & Call-Site `ExclusivityChecker`

### 3.1 `__accesses(...)` Clauses, `OriginAccessSetEntry` & Shared Engine (Mojo `1.3.0`, `origin-access-refinement.md`)
Compiler-checked per-root origin access contracts stored on `FnMetadata` as alpha-invariant **`OriginAccessSetEntry(root: OriginAccessRoot, allowed: SliceSpan[OriginId])`** (`ir/types.mojo`, `ir/transform.mojo`, `FnOriginMetadataAttr` tag `4`, `OriginAccessSetAttr` tag `2`; [`02`](02-mojoc-and-package-resolution.md) §2.4), with source spans stored out-of-line in `DeclMaterializer.access_clause_spans` and `Phase3TypedInfo.lambda_access_clause_spans`:

- **Syntax**: Appears after return type and `where` clauses on `def`, `lambda`, and `def(...)` function types:
  - Per-path clauses: `__accesses(none|imm|mut <path>, ...)` where `<path>` is an identifier or `self` with optional `.field` / `[index]` / `(...)` projections (e.g., `__accesses(none Self.origin)`, `__accesses(imm pair.first, mut pair.second)`).
  - Unsafe nested-origin escape hatches: `__accesses("__unsafe_nested_origins_read_only")` / `@__unsafe_nested_origins_read_only` (`NestedOriginAccess.ReadOnly = 1`) and `__accesses("__unsafe_nested_origins_read_none")` / `@__unsafe_nested_origins_read_none` (`NestedOriginAccess.ReadNone = 2`; default `Unrestricted = 0`; `FnMetadata.is_nested_ro()` derived).
- **Signature Validation & Shared Single-Source-of-Truth Engine**:
  1. **Sparse replacement per root & independent roots**: `arg_storage(i)` and `origin_param(o)` have independent defaults; listing `mut p.x` replaces root `p`'s default (forbidding reads of `p.y` unless `imm p.y` is listed), while `__accesses(none Self.origin)` suppresses pointee access and keeps `self` readable.
  2. **Validation (`loader/bridge_ast_helpers.mojo`, `sema/`)**: Rejects widening (`E-ACCESSES-WIDENING`), same-root overlap (`E-ACCESSES-OVERLAP`), unreachable roots (`E-ACCESSES-UNREACHABLE`), `var`/`out` (except `Self.origin` on `out self` ctors)/`*args` (`E-ACCESSES-INVALID-ARG`), invalid paths (`E-ACCESSES-INVALID-PATH`), and `AnyOrigin`/`OriginUnion`/`OriginSubtree`/`InteriorOrigin` (`E-ACCESSES-FORBIDDEN-ORIGIN`), and warns on redundant clauses (`W-ACCESSES-REDUNDANT`).
  3. **Shared Engine (`lifetimes/place_resolver.mojo` + `lifetimes/access_contract.mojo`)**: `compute_effective_accesses`, `build_call_arg_places`, and `IncomingAccessGroupId` drive all 4 enforcement points: (a) call-site exclusivity (`lifetimes/exclusivity.mojo`), (b) function subtyping & witness matching (`are_fn_access_contracts_compatible`, `05` §4), (c) callee-body checking (`lifetimes/access_check.mojo` wired in `lifetimes/pipeline.mojo` — emitting `E-ACCESS-CONTRACT-VIOLATION` + note to `access_clause_spans` while permitting reference propagation `Pointer(to=x)`/`Span(self)`/`-> ref[...]`/`self._len` under `none Self.origin` and skipping `@__unsafe_nested_origins_read_*`), and (d) per-path interior invalidation (`lifetimes/interior.mojo`, invalidating strictly `ea.perm == AccessPerm.mut`).
  4. **Forward-compat trait-abstraction seams (`--strict-generic-exclusivity`)**: Layer 5 `OriginNode.witness_origin`, `EmbeddedOriginSet` & `witness_origins_may_overlap` (`lifetimes/origin_utils.mojo`), per-param `IncomingAccessGroupId`, and associated `Origin` conformance coverage checks (`sema/traits.mojo`) implement the `exclusivity-trait-abstraction.md` seams (`E-EXCLUSIVITY-GENERIC-ALIAS`) opt-in behind `--strict-generic-exclusivity`.

### 3.2 Call-Site `ExclusivityChecker` (`src/mo_v4/lifetimes/exclusivity.mojo`)
1. **`ImmReg` vs. `ImmMem` Participation**: `ImmReg` args (`Int`) auto-dereference before the call and carry no `!lit.ref` origin (`f(mut list_int, list_int[0])` succeeds); `ImmMem` args (`String`), `ref` args, and structs with embedded origins (`Span`, `Pointer`, `MatrixView`) participate in exclusivity (`f(mut list_str, list_str[0])` fails).
2. **Parametric `ref` Default (`514f99ac31`)**: Parametric-mutability `ref[o]` arguments default to **read-only (`imm`)** for their referent at call sites (preventing false interior invalidation), while **embedded mutable / parametric origins remain mutable** unless refined by `__accesses(...)` or `ReadOnly`/`ReadNone`.
3. **Upward Tree Walk, Closure Captures & Element Disjointness (`UncheckedCallEmission.cpp:1623-1687`)**:
   - Processes closure captures first as one unit (`arg_idx = None`, **`MOCO-3241`** fix — escalating to `any_origin` only when a capture carries `any_origin`), then evaluates `compute_effective_accesses`; unwraps `origin_union` and `origin_mut_cast`, ignores `untracked_origin`, and checks `witness_origin` / opaque incoming groups under `--strict-generic-exclusivity`.
   - Walks upward from leaf (`is_leaf = True`) to root: two accesses to the same stripped origin conflict iff not same capture unit, `(not is_immut or not prev.is_immut)`, and `(is_leaf or prev.is_leaf)`.
   - Parent step transitions: `origin_field`, `origin_element`, and `interior_origin` clear `is_leaf = False` **while preserving `is_immut`** (`UncheckedCallEmission.cpp:1635-1638`); `origin_subtree` resets **`is_leaf = True`** (so `g(mut c~, c.b)` and `g(mut c.a~, c.a.x)` conflict, while disjoint `g(mut c.a~, c.b)` passes because stepping out of `origin_field(c, "a")` clears `is_leaf` on `c`).
   - **Element & Variadic Pack Disjointness (`MOCO-5418`)**: `element_indices_proven_disjoint` + `element_origins_may_overlap` + `install_fn_where_assumptions_phase5` allow disjoint concrete `tup[0]`/`tup[1]` & `pack[0]`/`pack[1]` and symbolic `i`/`j` proven distinct via `where i != j` / `where i > 0`, while rejecting same-element, whole-vs-element (`tup` vs `tup[0]`, `pack[0]` vs `*pack`), and unconstrained symbolic `i`/`j` with `E-EXCLUSIVITY-ALIAS`.

---

## 4. Flow-Sensitive `InteriorOriginTracker`, Subtrees & Origin Propagation (`src/mo_v4/lifetimes/interior.mojo`)

1. **Pre-Scan & Inverted Invalidation Map**:
   - Synthesizes `base["<magic>"]` for each `OriginSubtree(base)` so subtree borrows share the interior lattice.
   - `invalidation_map[ancestor]` maps each mutated origin to all dependent interior IDs; call/assign/closure-promotion invalidation uses `compute_effective_accesses` (invalidating strictly `ea.perm == AccessPerm.mut`) plus `element_origin_may_invalidate_base` (handling symbolic element overlap while preserving pure element-projection `__getitem__`/`__getitem_param__` receivers); `notice_invalidated_subtree_origins` maps every `OriginMutCast`/`OriginField`/`OriginElement`/`OriginSubtree` descendant beneath `base` to `base["<magic>"]` (not crossing `InteriorOrigin`).
   - Mutating `r: ref[coll._subtree] T` invalidates `coll["<magic>"]` itself (`OriginSubtree` self-invalidation: `r += 1; r += 2` fails on the second use).
2. **3-State `InteriorEntry` Lattice, Predecessor Joins & Dominance Check**:
   - States per interior ID: `NEVER_INIT (False, INVALID)`, `Invalidated (False, op)`, `Valid (True, def_op)`. CFG joins merge both interior states (invalidation dominates valid; two valids merge via `find_common_ancestor`) and `blk_decl_def`/`blk_sym_def` across all visited reachable predecessors (included in fixpoint `changed` convergence + plain whole-var non-`ref` LHS overwrite handling).
   - Re-definition preserves an earlier dominating `Valid(prev_def)` if uninterrupted; after invalidation, a new `Valid(def2)` rejects stale references whose defining point is not dominated by `def2` (`E-INTERIOR-INVALIDATED`). Non-literal interior tags at Phase 5 emit `E-INTERIOR-NON-LITERAL-TAG`.
   - `Span(list)` and `StringSpan(string)` (`1ac54ebfd2`) return interior origins (`List[T]._InteriorOrigin[...]`, `string_origin._get_owned_interior["bytes"]`); interior origins of `StaticOrigin` are accepted (`e3ee26d260`); `EnumLike._unsafe_get_enum_payload` returns `ref[origin_of(self)._subtree]` (`272633f0b6`); a struct field type may not name an interior origin that the struct's own type does not also name (Mojo `1.3.0`).
3. **Origin Propagation Rules**:
   - `self.origin` on a struct param resolves as `DeclKind.param_decl` (`Self.origin`), **never** `origin_field(self, "origin")`.
   - `__getitem_param__` evaluates its return `ref[...]` origin in the bound parameter env.
   - **Closure origin outlining & promotion**: Outlines captured interior/subtree origins into `?__interior_origin_N` params, promotes read-only captured origins to `ImmOrigin`, classifies multi-interior closure captures using fresh per-capture `local_bases`, and rejects deriving the same interior origin from a captured container while an interior ref is also captured (`E-CLOSURE-INTERIOR-ALIAS`).
   - **Conservative `AnyOrigin` lifetime extension**: `extra_origin_uses` extends dominating live indirect `VarDecl`s past `any_origin` ops.
   - **`RegisterPassable` return guard**: Rejects returning `origin_of(a)` for a non-`ref` argument `a` whose type `might_be_register_passable` (`E-REG-PASSABLE-ORIGIN-RET`), hinting `ref` with `MutOrigin` for `mut` args and `ImmOrigin` for `imm` args (no `ref` hint for owned `var`/`deinit`).

---

## 5. Phase 5 Origin Diagnostic Catalog

| Code | Severity | Condition |
|---|---|---|
| `E-ORIGIN-EQ-COMPTIME-IF` | Error | `Origin.equals`/`Origin.contains` used outside `where` clauses |
| `E-ANY-ORIGIN-FIELD` | Error | Struct field exposes `AnyOrigin` without `@__allow_legacy_any_origin_fields` |
| `W-ANY-ORIGIN-CAPTURE` | Warning | Closure captures `AnyOrigin` without `@__allow_legacy_any_origin_fields` |
| `W-UNSAFE-ORIGIN-ERASURE` | Warning (`--strict-origins`: Error) | Implicit `!lit.ref` conversion from `AnyOrigin` to concrete origin |
| `W-COMPTIME-STATIC-COERCION` | Warning (`--strict-origins`: Error) | Implicit `!lit.ref` conversion from `ComptimeOrigin` to `ImmStaticOrigin` |
| `E-EXCLUSIVITY-ALIAS` | Error | Conflicting mutable/immutable aliasing across call args / captures / `*pack` / elements |
| `E-EXCLUSIVITY-GENERIC-ALIAS` | Error (`--strict-generic-exclusivity`) | Opaque generic incoming-group or `witness_origin` overlap |
| `E-ACCESS-CONTRACT-VIOLATION` | Error | Callee body load/store/call violates declared `__accesses(...)` contract |
| `E-ACCESSES-*` / `W-ACCESSES-REDUNDANT` | Error / Warning | Invalid, widening, overlapping, unreachable, or redundant `__accesses(...)` clause |
| `E-INTERIOR-NEVER-INIT` | Error | Use of never-initialized interior reference |
| `E-INTERIOR-INVALIDATED` | Error | Use of invalidated or pre-redefinition interior/subtree reference |
| `E-INTERIOR-NON-LITERAL-TAG` | Error | Parametric non-literal interior origin tag at Phase 5 |
| `E-HIDDEN-INTERIOR-ORIGIN-FIELD` | Error | Struct field names an interior origin not named by the struct's own type |
| `E-CLOSURE-INTERIOR-ALIAS` | Error | Deriving interior origin from captured container while interior ref is captured |
| `E-REG-PASSABLE-ORIGIN-RET` | Error | Returning `origin_of(arg)` for non-`ref` `RegisterPassable` argument |

*External worked traces (`motoml`, `mostra`, `mnist_mojo`, `modular`) are consolidated in [`10-worked-traces-and-validation.md`](10-worked-traces-and-validation.md).*
