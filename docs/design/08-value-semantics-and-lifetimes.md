# 08 — Value Semantics, Linear Types, Sum Types & Lifetimes

> **v4 Package Mapping Note:** In `mo-lsp` v4 (legacy `src/mo_check/` removed, including `phase5_seal.mojo`), expression-level linear/match/closure checks live in **`src/mo_v4/sema_expr/`** (`linear_checks.mojo`, `match_checks.mojo`, `closure_checks.mojo`), and CFG-based init/deinit, ASAP destruction, `DestroyMode`, sum types, `MatchCoveringSpace`, and lifetime checks run directly on immutable `TypedBody` CoreIR in **`src/mo_v4/lifetimes/`** (`cfg.mojo`, `init_deinit.mojo`, `check_lifetimes.mojo`, `match_space.mojo`, `pipeline.mojo`) against zero-copy `FrozenBaseImage` origins. Unmarked short module paths in the body prose (e.g., `lifetimes/...`, `sema/...`) refer to the historical v3 layout superseded by the v4 modules listed above.

This document specifies **Phase 3/5 (Lifecycle Traits, Linear Types, Argument Conventions, Field-Sensitive Initialization, ASAP Destruction, Sum Types, Pattern Matching, and Control Flow)** of `mo-check`, targeting stable **Mojo `1.3.0`** (`421b1046`). Concrete v4 implementations live in `src/mo_v4/sema_expr/linear_checks.mojo` and `src/mo_v4/lifetimes/{cfg,init_deinit,check_lifetimes,match_space,pipeline}.mojo` (replacing historical v3 `phase5_seal.mojo` AST re-lowering). All IR contracts follow [`01-architecture-and-ir.md`](01-architecture-and-ir.md).

---

## 1. Lifecycle Trait Hierarchy, Synthesis & Linear Types (`lifetimes/lifecycle.mojo`)

```text
AnyType                              (no implicit destructor; all structs conform)
 ├── Deinitable                      (__deinit__(deinit self) + comptime __unsafe_is_trivially_deinitable: Bool)
 └── Movable                         (__init__(out self, *, deinit move: Self) + comptime __unsafe_is_trivially_movable: Bool)
      ├── Copyable(Movable)          (__init__(out self, *, copy: Self) + copy(self) + comptime __unsafe_is_trivially_copyable: Bool)
      │    └── ImplicitlyCopyable(Copyable)
      └── RegisterPassable(Movable)  (no memory identity on imm; all fields RP; no custom move ctor)
           └── TrivialRegisterPassable(Deinitable, ImplicitlyCopyable, Movable, RegisterPassable)
                                     (memcpy move/copy, no-op dtor; all fields TRP; no conditional conformance)
```

*(Note: Mojo `1.3.0` renamed triviality flags to `__unsafe_is_trivially_{deinitable,movable,copyable}` and stdlib predicates to `is_trivially_{deinitable,movable,copyable}`; old `__del__is_trivial` / `__*_ctor_is_trivial` names are ignored by the compiler.)*

1. **Defaults & `TypeConvention`**:
   - Every `struct` implicitly receives `AnyType`, `Deinitable`, `Movable` unless overridden (`not Trait` / `where`). `enum` additionally receives `Copyable`, `ImplicitlyCopyable`, `RegisterPassable`, `Equatable`, `Hashable`, `TrivialRegisterPassable`.
   - `DeclSignature.type_convention` tracks `memory_only` / `register_passable` / `register_passable_trivial`; conditional `TrivialRegisterPassable` emits `E-CONDITIONAL-TRP`.
   - Guarded `is_trivially_*` short-circuits `conforms_to(T, X) and downcast[T, X].__unsafe_is_trivially_*` (`MOCO-4525`).
2. **Linear Types (`not Deinitable [else "msg"]`)**:
   - Lowers to `ConformanceSpec(Deinitable, is_negated=True, else_message_sym)` + `DeclSignature.linear_error_msg_sym`. Legacy `@explicit_destroy("...")` emits `W-EXPLICIT-DESTROY-DEPRECATED` (or hard error if conflicting with unconditional `Deinitable` or duplicate `else "..."`); traits reject `not`/`where`/`else "..."`.
   - **Sound tri-state `evaluate_is_deinitable` (`lifetimes/lifecycle.mojo`)**: Returns `DeinitabilityResult(verdict: TriBool, ..., is_poisoned: Bool)` using shared `subst_struct_field_type` generic `pspan` substitution (`ParamDeclRef` and `ParamIndexRef(0, i) -> pspan[i]`). Depth caps, missing `Deinitable` trait, unresolved aliases/projections, and unexpanded variadic packs return `TriBool.unknown` (never unsound `TriBool.yes`); poisoned decls/types set `is_poisoned = True` (Rule E3); abandonment errors (`E-LINEAR-ABANDONED`) fire strictly on `verdict == TriBool.no`. On `&` trait compositions, any `Deinitable` member makes it `Deinitable`; all linear members keep it linear.
   - **Explicit consumption**: named `deinit self` method (may `raise`), ownership move (`return x^`, `sink(x^)`), `forget_deinit(x^)`, or `deinit(x^)` (requires `Deinitable`).
   - **Abandonment (`E-LINEAR-ABANDONED`)**: Unconsumed linear values on normal exit, early `return`/`break`/`continue`, overwrite, or `raise` edge fail with custom `else "..."` text (or `deinit self` method notes + `"value was not consumed when an error is thrown"` on raise edges).

---

## 2. Argument & Return Conventions (Canonical Mapping Table)

| Surface (`01` `ArgConvention`) | Lowered (`01` `LoweredArgConvention`) | Entry | Exit | Key Rules |
|---|---|---|---|---|
| `imm` (default) | `imm_reg` (`TRP`) / `imm_mem` | Init | Init | Read-only borrow. `imm_reg` (`has_address() == False`) carries no `!lit.ref` origin; `imm_mem` carries `ImmOrigin`. |
| `mut` | `mut_mem` | Init | Init | Exclusive mutable borrow; default values forbidden. |
| `owned_var` (`var`) | `owned_mem` (or `owned_reg` post-elab for `TRP`) | Init | Consumed | Transfer via `^`, rvalue, or `ImplicitlyCopyable`; non-`Movable` types CAN pass `x^` into `var` in-place. |
| `out` | `by_ref_result` (+ `by_ref_error` for `raises`) | **Uninit** | **Init** | Returning named `out res` by name (`return res`) emits `E-OUT-RETURN-BY-NAME`. |
| `deinit_arg` (`deinit`) | `deinit_mem` | Init | **Uninit** | Consuming method (`__deinit__` or named `deinit`); fields may move via `^`; on `raise`, `self` is marked destroyed. |
| `ref_arg` (`ref[o]`/`ref`) | `ref_param` / `mut_ref` | Init | Init | Auto-derefs on value read/copy; `-> ref[origin] T` requires explicit origin. |
| Variadic pack `*args: *Ts` | `pack_imm_mem` (`10`) / `pack_mut` (`11`) / `pack_owned_mem` (`12`) | Init | Init / Consumed | Pack container conventions pre-`LowerArgConventions`. |
| `comptime_param` | *(erased in Phases 2–4)* | — | — | Not present in Phase 5. |

---

## 3. Field-Sensitive Initialization, `MaybeUninit` & ASAP Destruction (`lifetimes/value_sema*.mojo`)

1. **`StructLayout` Bitvectors, Generic `pspan` Substitution & Reachability (`InitBitvectorState`)**:
   - Every local/memory-arg receives `[start_bit, end_bit)` recursively across struct fields substituted via shared `subst_struct_field_type` (`sema/phase5_seal.mojo` — mapping `ParamDeclRef` and `ParamIndexRef(0, i) -> pspan[i]` across `value_sema_layout.mojo`, `lifecycle.mojo`, `match_space.mojo`, and `sum_types.mojo`, handling generic wrappers such as `Box[Linear]` and `Optional[T]._value`), with `end_bit - 1` as the **whole-object bit** and bit `0` as the **reachability sentinel** (`tracked[0] == False` for unreachable blocks).
   - Uninit read / use-after-`^` -> `E-UNINIT-READ`. Uninit field at return in `__init__(out self)` -> `E-UNINIT-OUT-RETURN`.
   - **Raise out of partial `__init__`**: Demands only `end_bit - 1`, destroying strictly the already-initialized fields fieldwise.
   - **Partial move (`pair.first^`)**: Leaving a struct half-moved at scope exit (unless trivially destructible or all fields moved + marked destroyed) emits `E-PARTIAL-MOVE-DTOR`.
2. **`MaybeUninit[T]` & Low-Level Intrinsics**:
   - Backed by `kgen.untagged_union` (`4b9618383b`), conditionally `Copyable` (not `ImplicitlyCopyable`, `81fd0308a1`) and `Deinitable where is_trivially_deinitable[T]()`.
   - Models `write`, `unsafe_assume_init`, `unsafe_assume_init_ref`, `unsafe_deinit`, `unsafe_forget`, and `lit.ownership.mark_initialized`.
3. **Bottom-Up Reverse-Walk ASAP `__deinit__`, `DestroyMode` & Context Managers**:
   - **Terminator borrows & reverse ASAP**: Seeds reverse liveness with `block_term_used_borrows[bi]` (`cond_branch`, `switch_branch`, `ret`, `raise_exc` — so `return r[]` / `if r[] > 0:` extend owner liveness) and extends owners of all `origin_accesses` and `extra_origin_uses` (`AnyOrigin` conservative extension) past their last borrowing use (including trivial values while fields are in use, `fb67d72a73`).
   - **Loop field-store preservation (`#7759`, `fc980268d5`)**: When a variable's last use in a `for`/`while` loop is a store to one of its fields (`v.field = x`), the loop back-edge keeps the whole variable live so it is destroyed once after the loop rather than per iteration.
   - **`enum DestroyMode` (`lifetimes/value_sema_layout.mojo`)**: Distinguishes **`DestroyMode.whole_obj_only`** (`deinit self` / partial-`__init__` unwind -> sets only `end_bit - 1` so unconsumed fields still clean up) from **`DestroyMode.full_range`** (`forget_deinit`, `MaybeUninit.unsafe_forget`, non-`deinit self` `lit.ownership.mark_destroyed`, and `pattern_move_out` -> `mark_range([start_bit, end_bit), True)`, closing `MOCO-5454`).
   - Concrete dead `comptime if` arms are pruned (`tracked[0] = False`); parametric `comptime if` arms are all checked and joined (`merge_join`).
   - **Context managers (`with` / `__exit__`, Mojo `1.3.0`)**: Lvalue context managers borrow in place (no copy check on non-`Copyable`); consuming `__enter__` + `__exit__` is rejected (`E-WITH-CONSUMING-ENTER-AND-EXIT`); validates 0-arg `__exit__(self)` and 1-arg `__exit__(self, error: E) -> Bool` (`invalid-with-exit`, supporting `var`/`deinit`/`ref`/`mut`/`imm self`); persists `ResolvedWithInfo` + `CfgWithMeta` + synthetic LIFO `with`-exit ops and unwind simulation so linear managers consumed by `var`/`deinit` `__exit__` pass without false `E-LINEAR-ABANDONED` while post-`with` reads emit `E-UNINIT-READ`.

---

## 4. Sum Types, Pattern Matching, Heterogeneous `try`/`except` & CF Parity

### 4.1 `enum` vs. `union` (`lifetimes/sum_types.mojo`)

Stabilized as hard keywords in Mojo `1.3.0` (`d96cf4d82b`, `d387ee24ce`); legacy `__enum`/`__union` remain accepted with deprecation warnings. Bare `enum`/`union` are rejected as variables, parameters, fields, cases, keyword args, free functions, or modules unless backticked (method names such as `Set.union()` and `.enum`/`.union` attributes remain allowed).

| Property | `enum` | `union` |
|---|---|---|
| **Case Syntax** | `case A` (payload-free; `case A()` -> `E-ENUM-CASE-PAYLOAD`) | `case name()` or `case name(T, ...)` (bare `case name` -> `E-UNION-CASE-PARENS`; labeled payloads & special-method shadowing rejected) |
| **Payload Rule** | No payloads | Must satisfy every lifecycle/passability trait the `union` conforms to without user override (default `Deinitable & Movable`; `TRP` requires all payloads `TRP`). Rejects trait types and direct recursive by-value payloads. |
| **Backing Trait** | `std.builtin._enum.__Enum(EnumLike)` | `std.builtin._enum.__Union(EnumLike)` + `__UnionStorage` |
| **Implicit Traits** | `AnyType`, `Deinitable`, `Movable`, `Copyable`, `ImplicitlyCopyable`, `RegisterPassable`, `Equatable`, `Hashable`, `TrivialRegisterPassable` | `AnyType`, `Deinitable`, `Movable` only |
| **Forbidden** | `var` fields, `@fieldwise_init`, `case C(...)` | `var` fields, `@fieldwise_init`, conditional `TRP`, bare `case C` |

### 4.2 Pattern Matching & `MatchCoveringSpace` (`lifetimes/match_space.mojo`)
- **`guard case P(x) = e else: <exit>`** (stabilized in Mojo `1.3.0`, deprecating `__guard` and semicolon `;` multi-clause conditionals per `a0cd4ad50a`): `else` body must diverge (`return`/`raise`/`break`/`continue`/`abort()`).
- **Payload Ownership, `Optional` UAF Fix & `MOCO-5454`**:
  - Pattern testing borrows first so failed guards (`case .A(var x) if cond:`) leave the subject intact.
  - Enum/union/`Optional` payload bindings return interior origins and invalidate on subject reassignment (`#7840`); recursive list patterns (`#7844`, `#7957`, `383ded9151`) and negative numeric literals (`#7300`) are supported, while positional initializer-list patterns on structs (`case .range({0, 5}):`) are rejected with field-name suggestions.
  - **Sound `pattern_move_out` & `#7767` ([`PLAN.md`](../PLAN.md#43-non-moco-compiler-format--stdlib-gaps) §4.3)**: On unguarded `MRValue` consumption of `Tuple[*Ts]`, `Optional[T]`, or remediated `union` (`MOCO-5454`), uses `DestroyMode.full_range` (`mark_range([start_bit, end_bit), True)`) — disarming internal storage (`Optional._value: Variant`) so `Optional[Deinitable]` never double-destroys and `Optional[Linear]` diagnoses `E-LINEAR-ABANDONED` on `'Optional'` only on non-consuming `.none`/fallthrough paths. Across `(ref r, var x) = ...`, `var x, ref r = ...`, `match` arms, and `for` targets (`#7767`), mixing `ref`/borrow with owned `var` (or guarded tuple arms) requires `ImplicitlyCopyable` for owned elements (`E-NON-IMPLICITLY-COPYABLE`) and skips `pattern_move_out`.
  - `ref` bindings require a memory origin.
- **`MatchCoveringSpace` (`lifetimes/match_space.mojo`)**: Tracks `finite_ctors`, `open_ctors`, `product` (up to 1024 cells; multi-arg `union` payloads lower to `CoveringSpace.product([sub_spaces])` using `subst_struct_field_type`), `literal_set`, `single_literal(String)` (incl. `Int`/`SIMD`/`String`/`StringSpan`/`StaticString`), `unit_payload`, `closed`, and `too_complex`, using recursive `_intersect_space` for product splitting. Guarded arms never contribute to coverage. Emits `W-NON-EXHAUSTIVE-MATCH` and unreachable-arm warnings.

### 4.3 Heterogeneous Typed `try` / `except` / `finally` (Mojo `1.3.0`)
- Supports untyped (`except:`, `except e:`, `except as e:`) and heterogeneous typed handlers (`except IOError as e:`, multiple ordered `except` clauses with `W-UNREACHABLE-EXCEPT`; `typed-raises-heterogenous.md`, `254e36fb48`, [`05`](05-type-inference-and-overloads.md) §4, item 5).
- Phase 3 persists `ResolvedTryInfo` (ordered `TryRaiseSet` subtraction, `E-TRY-ERROR-UNIFY`, `E-UNHANDLED-RAISES`, and `#7819` exact error preservation across `finally` & bare `raise`); Phase 5 emits invoke-style per-op `try` block splits on raising ops (`op.is_raising`) with exact typed unwind edges (`except_target_by_bb`) through cloned `finally`/`with` blocks, and enforces `E-TRY-ERROR-ORIGIN-ESCAPE` across **all** typed and untyped `except` clauses without duplicating Phase 3's `E-TRY-ERROR-UNIFY`.
- `lowerTryFinally` clones `finally` regions post-order before every exiting terminator (`return`, `ErrorReturnOp`, `break`, `continue`), alpha-renaming locals; `CheckLifetimes` verifies linear consumption and `Deinitable` cleanup along both normal and raise edges.

### 4.4 `O(1)` `SemanticCFG` Indices & Control-Flow Parity Checks (`lifetimes/cfg.mojo`)
`SemanticCFG` maintains `O(1)` indices (`decl_to_value`, `sym_to_values`, `decl_def_ops`, `op_by_expr`, `block_op_index` — giving `O(1)` `DomTree.dominates_op`), emits a real loop header + backedge for `comptime for` whenever `trips >= 2` or trip count is symbolic (straight-line only for `trips == 1`), and lowers runtime `guard` with per-clause failure edges to `else_bb` and `CfgTerminator.unreachable` on falling-through `else` (`E-GUARD-ELSE-FALLTHROUGH`, `'guard'` wording):
1. `E-BREAK-OUTSIDE-LOOP`: `break`/`continue` outside enclosing loop in the same `FnDecl`.
2. `E-OUT-RETURN-BY-NAME` / `E-UNINIT-OUT-RETURN`: returning named `out` arg or returning with unset `out` bits.
3. `E-MISSING-RETURN`: reachable normal exit in non-`None`/non-`Never` fn without `out` param, or bare/unexpected `return`.
4. `E-MUTATE-IMMUTABLE`: mutating `imm` param, `comptime` alias, `ParamDecl`, or `ImmOrigin` ref.
5. `W-NON-EXHAUSTIVE-MATCH`: uncovered closed enum/bool/product match arms.
6. `E-UNHANDLED-RAISES`: calling an effectively raising fn (`is_raising and error_type != NeverType`, `MOCO-4470`) outside a `raises` caller or catching `try`/`except`.
7. `E-GUARD-ELSE-FALLTHROUGH`: runtime `guard ... else:` body falls through without diverging.

---

## 5. Phase 5 Value-Semantics & Lifetime Diagnostic Catalog

| Code | Severity | Condition |
|---|---|---|
| `E-LINEAR-ABANDONED` | Error | Unconsumed linear (`not Deinitable`) value on normal/raise exit or overwrite |
| `W-EXPLICIT-DESTROY-DEPRECATED` | Warning | Legacy `@explicit_destroy` on struct or trait |
| `E-OUT-RETURN-BY-NAME` | Error | Returning named `out` parameter (`return res`) |
| `E-UNINIT-OUT-RETURN` | Error | Returning with uninitialized `out` parameter / `self` field |
| `E-MISSING-RETURN` | Error | Missing or mismatched `return` value on reachable path |
| `E-BREAK-OUTSIDE-LOOP` | Error | `break`/`continue` outside enclosing loop |
| `E-MUTATE-IMMUTABLE` | Error | Mutating `imm` arg, `comptime` alias, or immutable `ref` |
| `W-NON-EXHAUSTIVE-MATCH` | Warning | Non-exhaustive `match` over closed domain |
| `E-UNHANDLED-RAISES` | Error | Unhandled call to effectively raising function |
| `E-UNINIT-READ` | Error | Use of uninitialized or moved-from (`^`) value |
| `E-PARTIAL-MOVE-DTOR` | Error | Field moved out of live non-trivially-destructible struct |
| `E-ENUM-CASE-PAYLOAD` | Error | Payload syntax on `enum` case |
| `E-UNION-CASE-PARENS` | Error | Missing `()` on payload-free `union` case |
| `E-UNION-NON-MOVABLE` | Error | `union` payload missing required lifecycle trait |
| `E-CONDITIONAL-TRP` | Error | Conditional conformance to `TrivialRegisterPassable` |
| `E-TRY-ERROR-ORIGIN-ESCAPE` | Error | Caught error type captures origin local to `try` body (typed & untyped) |
| `E-TRY-ERROR-UNIFY` | Error | Cannot unify raised error types for catch-all `except` |
| `W-UNREACHABLE-EXCEPT` | Warning | Typed `except` clause matches empty remainder of `TryRaiseSet` |
| `E-GUARD-ELSE-FALLTHROUGH` | Error | Runtime `guard ... else:` branch falls through without diverging |
| `E-WITH-CONSUMING-ENTER-AND-EXIT` / `invalid-with-exit` | Error | Consuming `__enter__` + `__exit__`, or invalid `__exit__` signature |

*External worked traces (`motoml`, `mostra`, `mnist_mojo`, `modular`) are consolidated in [`10-worked-traces-and-validation.md`](10-worked-traces-and-validation.md).*
