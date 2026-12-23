# 01 — Implementation Architecture, Canonical IR & Phase Contracts

This document is the **authoritative structural contract** for `mo-check` (`src/mo_check/`), targeting stable **Mojo `1.3.0`** (`421b1046`, pinned in `pixi.toml`). Concrete definitions live in `src/mo_check/ir/` and `src/mo_check/diag/`; this specification defines the frozen cross-subsystem contracts, invariants, and phase boundaries.

---

## 1. Mojo `1.3.0` Architecture & Coding Invariants

### 1.1 Core Idioms & Origin-Safety Policy

| Concept | Enforced Pattern (`src/mo_check/`) | Prohibited Anti-Pattern |
|---|---|---|
| **Functions & bindings** | `def`, `var`, `comptime`, `raises` before `->`, `guard` | `fn`, `let`, `alias`, `@parameter`, bare `x = ...`, legacy `__guard` |
| **Lifecycles & passability** | `@fieldwise_init`, `TrivialRegisterPassable`, `RegisterPassable`, `Copyable`, `ImplicitlyCopyable`, `Movable`, `Deinitable` | `@value`, `@register_passable("trivial")`, `__del__`, `borrowed`/`read`/`inout`/`owned` |
| **Generic struct params** | `Self.ParamName` inside struct bodies | Bare `ParamName` inside generic struct fields/methods |
| **Flat enums & sum types** | `enum Name(...)`, `union Name(...)`, `Optional.some`/`.none` | Legacy `__enum`/`__union`, manual `EnumLike` boilerplate, raw `UInt8` magic constants, legacy `.Some`/`.None`, direct recursive `Optional[Self]` |
| **Arenas & contiguous views** | `List[T]` backing pools + `SliceSpan(start: UInt32, count: UInt32)` returning `ImmSpan[T, List[T]._InteriorOrigin[origin_of(self._pool)]]` | Per-node heap allocations, raw `UnsafePointer`, negative `List` indexing |
| **Origin safety & `__accesses`** | Tracked parametric `Pointer[T, Self.o]` + `__accesses(none\|imm\|mut <path>)` on helper/view methods; `ImmUnsafeUntrackedOrigin` restricted strictly to C-FFI boundaries (`mojoc/mpkg.mojo`) | Unnecessary `unsafe_origin_cast[ImmUntrackedOrigin]`, `AnyOrigin` / `ImmutAnyOrigin` escapes (`sema/overload.mojo` eliminated), unguarded FFI buffer pointers |
| **Fixed arrays & numeric bounds** | `Array[T, N]`, `Int.max`, `Int64.min` / `.max`, `UInt64.max` | Removed `InlineArray`, deprecated `.MAX`/`.MIN` |
| **Hash-consing tables** | `Dict[K, V]` via `.find(key)` + `if case .some(id) = ...:` | Unchecked `dict[key]` (raises `DictKeyError`), string-keyed type maps |
| **Stdlib imports** | `from std.collections import ...`, `from std.hash import ...`, `from std.memory import ...` | Legacy unprefixed `collections`/`memory`/`hashlib` |

### 1.2 Two-Layer Consolidation & Memory Model

1. **Zero Recursive Pointers in IR**: Every IR graph edge is a 32-bit `UInt32` newtype index into a contiguous `List[T]` arena (`src/mo_check/ir/ids.mojo`). Persistent slices store `SliceSpan(start: UInt32, count: UInt32)` into flat sub-pools.
2. **Layer 1 — Single `mut`-Arena Canonical IR, `WellKnownSyms` & `StdSymbols`** (`src/mo_check/ir/`):
   - All structural canonicalization (`TypeArena`, `ParamExprStore`, 5-layer `OriginArena`) executes through one mutable-arena normalizer — zero duplicated read-only (`RO`) vs mutating (`MUT`) normalizer paths.
   - `src/mo_check/ir/interner.mojo` (`WellKnownSyms`) pre-interns **124** `SYM_*` constants (`0..123`, `SYM_WELL_KNOWN_COUNT = 124`), and `src/mo_check/ir/std_symbols.mojo` (`StdSymbols`, 7 `TrivialRegisterPassable` decl/type groups + 18 `TRAIT_BIT_*` flags, strictly `imm self` queries, dual-mount parity across `std.mojoc` and `-I Mojo/stdlib`) eliminates all hardcoded stdlib type/trait string checks (`raw_stdlib_strings=0` across all **12** scanned packages, enforced by `tests/invariants/lint_invariants.py`).
   - `src/mo_check/ir/transform.mojo` provides the single exhaustive iterative post-order IR DAG transformer (`IrRewriteHook`) over all `TypeNode` and `ParamExprNode` variants.
3. **Layer 2 — Single `WhereAssumptionSet`-Parameterized Evaluator & Unifier** (`src/mo_check/eval/`, `src/mo_check/sema/`):
   - Comptime evaluation (`eval/{target_env,comptime_mem,comptime_ffi,sig_finalize,comptime_dag_*}.mojo`; [`03`](03-comptime-evaluation.md)), `where`/assumption proving (`04`), and rigid type/origin unification (`sema/{fn_matching,infer_core,overload_cand_{state,return}}.mojo`; [`05`](05-type-inference-and-overloads.md)) share one cycle- and SCC-guarded engine parameterized by `assumptions: WhereAssumptionSet` (empty assumptions = rigid unification), using concrete `InferHooks` (`sema/infer_core.mojo`) and unified concrete `FnWitnessMatcher` (`sema/fn_matching.mojo`).
4. **15-Layer Acyclic DAG, Read-Only Phase 5 & Incremental Snapshot / LSP Architecture (M11–M12)**:
   - `src/mo_check/` is organized as a strictly acyclic **15-layer DAG** (**135 modules**, enforced by `test_layer_dag_is_acyclic_and_ordered`): `ir -> diag|syntax|mojoc -> vfs -> loader -> eval -> sema -> lifetimes -> index|driver -> workspace -> query -> lsp` (with `cli` depending on `driver` independently of `index`/`workspace`/`query`/`lsp`).
   - Stack-scoped `SolverContext` holds per-query transient state (`InferVarTable`, `WhereAssumptionSet`, `DeferredTypingContext`), while Phase 5 runs behind a **compile-time read-only `imm dm` / `imm arenas` boundary** (`sema/phase5_seal.mojo` + `lifetimes/scratch.mojo`).
   - **v3 Incremental & LSP Layers (M11–M12)**: `ir/sync.mojo` (`FrozenArc[T]`, `CancelToken`) and `ir/arenas.mojo` (`IrArenas`, `FileBodyArena`, tracked-origin `LayeredIrView`) partition immutable `.mojoc` arenas (`TAG_BASE`, `mojoc/workspace_base.mojo:WorkspaceBase`), frozen Phase 2 signatures (`TAG_SIG`, `loader/sig_overlay.mojo:WorkspaceSignatureOverlay`), and per-file body IR (`TAG_LOCAL`), queried by stack-scoped `BridgeQueryCtx` / `EvalQueryCtx` / `InferQueryCtx` under `vfs/` (`VfsStore`/`FileSnapshot`), `index/` (`SpatialSpanIndex`/`WorkspaceRefIndex`), `workspace/` (`WorkspaceDb`), `query/` (`LspQueryApi`), and L10 `lsp/` (`LspServer` + `cmd/mo_lsp_cli.mojo`, built with `MO_CHECK_STRICT_INVARIANTS=False` and `ComptimeFFIPolicy.disabled_lsp` forced ON).

---

## 2. Canonical `UInt32` ID Newtypes & Arena Ownership

Defined in [`src/mo_check/ir/ids.mojo`](../../src/mo_check/ir/ids.mojo) (`TrivialRegisterPassable`, `Equatable`, `Hashable`, `Writable`; `INVALID = Self(0xFFFF_FFFF)`), alongside `SliceSpan` (unmasking `local_start()` in `SliceSpan.view`), `IdArena[T]`, `FileSpan(file: FileId, start_byte: UInt32, end_byte: UInt32)`, and `TriBool` (`no`, `unknown`, `yes`). All 9 tiered IR arenas (`StringInterner`, `DeclArena`, `ScopeArena`, `TypeArena`, `ParamExprStore`, `OriginArena`, `ConstraintArena`, `TraitRefArena`, `ConformanceArena`) partition IDs via the top 2 bits (`TAG_BASE = 0x0000_0000`, `TAG_SIG = 0x4000_0000`, `TAG_LOCAL = 0x8000_0000`; `ir/arenas.mojo` `IrArenas` / `FileBodyArena` / `LayeredIrView` + `ir/sync.mojo` `FrozenArc[T]` / `CancelToken`). `FileAstArena` (`syntax/ast.mojo`) stores 8-byte `LocalSpan`, `CallDelimMeta`, `AttrSpanMeta`, and `DeclSubSpans` sub-spans alongside `ExprId`/`StmtId`. UTF-16 line/column indexing lives in [`src/mo_check/ir/line_index.mojo`](../../src/mo_check/ir/line_index.mojo) (`FileLineIndex`), and all IR/AST invariant `abort()` traps are gated behind `MO_CHECK_STRICT_INVARIANTS` (M7 `53f4b6f`).

| ID Newtype | Owning Arena (Source File) | Hash-Consed? | Primary Producer | Primary Consumers |
|---|---|---|---|---|
| `ModuleId` | `PackageGraphArena` (`loader/module_loader.mojo`) | By canonical path / mount | Phase 1 (`ModuleLoader`) | Phases 1–6 |
| `FileId` | `SourceFileTable` (`loader/module_loader.mojo`) | By canonical path / archive | Phase 1 (Source & `.mojoc`) | Phases 1–6 (`FileSpan`) |
| `ScopeId` | `ScopeArena` (`ir/decls.mojo`) | No (lexical parent tree) | Phase 1–2 (`ScopeIndexer`) | Phases 2–5 |
| `DeclId` | `DeclArena` (`ir/decls.mojo`) | No (1 slot/decl; unified `.mojo`/`.mojoc`) | Phase 1–2 (`DeclMaterializer`) | Phases 2–6 |
| `TypeId` | `TypeArena` (`ir/types.mojo`) | **Yes** (`Dict[TypeKind, TypeId]`) | Phases 2–4 | Phases 2–6 |
| `ParamExprId` | `ParamExprStore` (`ir/param_expr.mojo`) | **Yes** (`Dict[ParamExprNode, ParamExprId]`) | Phases 2–4 | Phases 2–5 |
| `OriginId` | `OriginArena` (`ir/origins.mojo`) | **Yes** (`Dict[OriginNode, OriginId]`) | Phases 2–5 | Phases 3–5 |
| `ConstraintId` | `ConstraintArena` (`ir/traits_ir.mojo`) | **Yes** (`ConstraintNode`) | Phases 2–4 | Phases 3–4 |
| `TraitRefId` | `TraitRefArena` (`ir/traits_ir.mojo`) | **Yes** (`(DeclId, SliceSpan[ParamExprId])`) | Phases 2–3 | Phases 3–4 |
| `ConformanceId` | `ConformanceArena` (`ir/traits_ir.mojo`) | Indexed by `(target, trait)` | Phases 1–3 | Phases 3–4 |
| `ExprId` | `FileAstArena` (`syntax/ast.mojo`, per `FileId`) | No (per-file arena) | Phase 1 (`Parser`) | Phases 2–6 |
| `StmtId` | `FileAstArena` (`syntax/ast.mojo`, per `FileId`) | No (per-file arena) | Phase 1 (`Parser`) | Phases 2–6 |
| `DiagId` | `DiagnosticEngine` (`diag/engine.mojo`) | No (append-only log) | Phases 1–5 | Phase 6 (`ErrorType(DiagId)`) |

---

## 3. Zero-`Unknown` Type Representation (`src/mo_check/ir/types.mojo`)

### 3.1 Five Mutually Exclusive Non-Concrete States
Mojo is statically typed; valid expressions never degrade to an `"unknown"` wildcard:
1. **Pre-Resolution Decl Slot**: `DeclResolvedness.unresolved_slot` paired with `DeclSignature.type_id == TypeId.INVALID` (only on `var_decl`/`alias_decl` prior to Phase 2/3 resolution; **never** interned in `TypeArena`).
2. **Pre-Contextual Expression (`UValue`)**: Transient Phase 3 inference value (`.member`, `{...}`, `[...]`, overloaded callables; [`05`](05-type-inference-and-overloads.md) §2). Never escapes its enclosing statement.
3. **Rigid Symbolic / Dependent Types**: `param_index_type(depth, index)`, `param_decl_type(DeclId)`, `type_projection(base, member, args)`. Never unify permissively with unrelated concrete types.
4. **Bottom (`NeverType`)**: `never_type()` (`!kgen.never`) for diverging expressions and non-raising `raises Never` instantiations.
5. **Post-Diagnostic Poison (`ErrorType(DiagId)`)**: `error_type(DiagId)` (`!lit.typecheckerror`), requiring a valid emitted `DiagId` (Rule E1). Unification returns `poisoned(diag_id)` (never wildcard `True`), and `OverloadSet` marks itself erroneous (Rule E3).

### 3.2 `TypeKind` (43 Variants), Conventions & `FnMetadata`
Implemented in [`src/mo_check/ir/types.mojo`](../../src/mo_check/ir/types.mojo):

- **43 `TypeKind` variants** grouped by role:
  - *Nominal & algebraic*: `struct_type`, `kgen_struct_type`, `tuple_type`, `variant_type`, `untagged_union_type`, `simd_type`, `pointer_type`, `pop_array_type`, `m_array_type`, `m_aligned_bytes_type`.
  - *Traits & metatypes*: `trait_type`, `trait_intersection` (sorted/deduplicated; 1-elem collapses to `trait_type`), `some_trait`, `meta_type` (capped at depth 2; depth > 2 falls back to `type_type`, `LITTypes.cpp:786-793`), `type_type`, `non_struct_type`.
  - *Functions & generators*: `fn_type`, `fn_literal_type`, `generator_type`, `func_gen_type_builder`, `type_signature`, `coroutine_type`.
  - *References & origins*: `ref_type`, `ref_pack`, `origin_type`, `origin_set_type`, `repl_result_ref_type`.
  - *Primitives & literals*: `dtype_type`, `string_type`, `none_type`, `never_type`, `target_type`, `build_info_type`, `pop_int_literal_type`, `pop_float_literal_type`, `mlir_index_type`, `mlir_int_type`, `mlir_float_type`, `mlir_deferred_type`, `mlir_opaque_type`.
  - *Symbolic, modules & poison*: `param_index_type`, `param_decl_type`, `type_projection`, `module_type`, `error_type(DiagId)`. *(Note: `StringLiteral` uses `struct_type(DeclId(StringLiteral), [string_val])` with `!kgen.string` (`string_type`), so there is no `pop_string_literal_type`.)*
- **`ArgConvention` (8 surface conventions)**: `imm`, `mut`, `owned_var`, `out`, `deinit_arg`, `ref_arg`, `comptime_param`, `unresolved` (parse-time partially untyped lambda convention).
- **`LoweredArgConvention` (14 lowered Phase 5 / `KGEN::ArgConvention` codes `0..13`)**: `imm_reg`, `imm_mem`, `owned_reg`, `owned_mem`, `deinit_mem`, `mut_mem`, `ref_param`, `mut_ref`, `by_ref_result`, `by_ref_error`, `pack_imm_mem`, `pack_mut`, `pack_owned_mem`, `unresolved` (`= 13`). Mapping table lives in [`08`](08-value-semantics-and-lifetimes.md) §2.
- **`FnMetadata`** (hash-consed in `TypeArena._fn_metadata_pool`): captures `is_raising`, `error_type`, `is_async`, `is_thin`, `is_c_abi`, `has_ref_result`, `effects_unresolved` (`fn_effects & (1 << 10)`), `named_out_arg_idx: Int16`, `arg_attrs_span: SliceSpan` (**`MOCO-4022`** uniqueness), `num_implicit_origin_decls: UInt16`, `capture_origins: SliceSpan`, `defines_interior_origins: Bool`, **`nested_origin_access: NestedOriginAccess`** (`Unrestricted = 0`, `ReadOnly = 1`, `ReadNone = 2`, with derived `is_nested_ro()`), and **`access_sets: SliceSpan`** of alpha-invariant **`OriginAccessSetEntry(root: OriginAccessRoot, allowed: SliceSpan[OriginId])`** backed by `_access_set_pool`/`_access_origin_pool` (with out-of-line `access_clause_spans`; see [`07`](07-origins-and-interior-origins.md) §3).

### 3.3 Hash-Consing & `O(|V|)` DAG Sharing (`Pair[U_511, U_511]`)
`TypeArena` deduplicates every sub-slice (`_param_id_pool`, `_fn_param_pool`, `_constraint_id_pool`, `_type_id_pool`, `_trait_ref_pool`) via `O(1)` hash-bucket maps (`Dict[UInt64, List[SliceSpan]]`). Each `TypeNode` caches `canonical_id: TypeId` outside its hash-consing key. Consequently `U_k = Pair[U_{k-1}, U_{k-1}]` allocates exactly **512 `TypeId` nodes** for `U_511`, and memoized traversal/unification runs in `O(|V|)` with zero truncation epochs.

---

## 4. Two-Domain Comptime Representation (`src/mo_check/ir/param_expr.mojo`)

Compile-time parameter-domain values (`PValue` / `ParamExprNode`) are strictly separated from runtime SSA expressions (`ExprDest` / `CValue`):

- **`PValue` (23 variants)**: `int_val`, `bigint_val`, `bool_val`, `float_val`, `simd_val`, `string_val`, `dtype_val` (canonical `UInt16` code — never raw MLIR string), `type_val`, `origin_val`, `origin_set_val`, `param_list_val`, `struct_val`, `enum_val`, `ref_pack_val`, `generator_val`, `mem_ref_val`, `symbolic_param_expr`, `none_val`, `singleton_val`, `ellipsis_val`, `target_val`, `build_info_val`, `error_pval(DiagId)`.
- **`ParamOpCode` (61 variants)**: arithmetic (`add`, `add_no_wrap`, `sub`, `sub_no_wrap`, `mul`, `mul_no_wrap`, `min`, `max`, `div`, `div_s`, `div_u`, `mod`, `floordiv`, `ceildiv`, `ceil_div_s`, `ceil_div_u`, `floor_div_s`, `rem_s`, `rem_u`, `neg`), bitwise (`bit_and`, `bit_or`, `bit_xor`, `shl`, `shr`), signed & unsigned comparisons (`eq`, `ne`, `lt`, `le`, `gt`, `ge`, `lt_u`, `le_u`, `gt_u`, `ge_u`), logical/control (`logical_and`, `logical_or`, `logical_not`, `select`), target/env/layout (`current_target`, `target_has_feature`, `target_get_field`, `accelerator_arch`, `cross_compilation`, `get_env`, `get_sizeof`, `get_alignof`), meta/apply/memory/strings (`apply`, `apply_result_slot`, `rebind`, `ptr_bitcast`, `load_from_mem`, `variadic_ptr_map`, `variadic_ptrremove_map`, `attr_to_str`, `data_to_str`, `string_address`, `str_concat`, `function_get_arg_types`, `float_literal_isa`, `enclosing_struct_ctx`).
- **`ParamExprNode` (25 variants)**: `value(PValue)`, `param_index_ref`, `param_decl_ref`, `quote_node`, `param_op`, `param_identical`, `type_conforms_to_trait`, `upcast`, `downcast`, `type_param`, `origin_eq`, `origin_set_union`, `unpacked`, `is_refined_type`, `apply`, `struct_extract`, `struct_extract_named`, `get_witness`, `bind_params`, `param_list_concat`, `param_list_size`, `param_list_get`, `param_list_tabulate`, `param_list_reduce`, `reflect_query(ReflectOpKind, ParamExprId, UInt32, ParamExprId, TypeId)` (explicit 5-tuple avoiding high-bit `TAG_SIG`/`TAG_LOCAL` collision; [`03`](03-comptime-evaluation.md) §5.1).
- **`ReflectOpKind` (18 variants)**: `type_name`, `base_type_name`, `struct_field_types`, `struct_field_names`, `struct_field_index_by_name`, `struct_field_type_by_name`, `struct_field_offset_by_index`, `struct_field_offset_by_name`, `is_struct_type`, `fn_is_c_abi`, `fn_param_count`, `fn_param_names`, `fn_is_raising`, `num_annotations`, `annotation_value`, `annotation_type`, `linkage_name`, `source_name`.

---

## 5. Canonical 5-Layer `OriginNode` Algebra (`src/mo_check/ir/origins.mojo`)

Matching `LITAttrs.td` and `LITAttrs.cpp` (Mojo `1.3.0`, including `OriginElementAttr`):

```text
Layer 1: OriginUnion          {a, b, ...}          (empty = UntrackedOrigin(mut))
   │
Layer 2: OriginMutCast        mutcast<mut>(x)      (pushes inside Layer 1; folds onto Any/Comptime)
   │
Layer 3: OriginSubtree        subtree(x)           (pushes mutcast out; distributes into Layer 1)
   │
Layer 4: OriginField /        x->field / x[idx] /  (never wraps OriginSubtree; pushes mutcast out;
         OriginElement /      x["tag"]              distributes into Layer 1)
         InteriorOrigin
   │
Layer 5: OriginLeaf           ParamDeclRef | ParamIndexRef | ImplicitOriginRef |
                              WitnessOrigin | StaticOrigin | ComptimeOrigin |
                              AnyOrigin | UntrackedOrigin
```

**Mandatory `OriginArena` Canonicalization Invariants** (`14` `OriginNode` variants across 5 layers):
1. **`OriginUnion`**: Empty `{}` -> `untracked_origin(mut)`; 1-element `[x]` -> `x`; any `any_origin` absorbs the union (preserving `POC::And` mutability); nested unions flatten; `subtree(x)` (even under `mutcast`) absorbs descendants rooted at `x`; `intern_union_typed` applies `LITAttrs.cpp:376-400` element absorption (`{x, x[0]} -> x`, `{x, x[0].y} -> x`, preserving `{x[0], x[1]}` & `{x, x.y}`); operands are sorted canonically and deduplicated; heterogeneous mutability computes `meet_mutability` (`POC::And`) and wraps mismatched members in `origin_mut_cast`.
2. **`OriginMutCast`**: Identity if `target == inner`; folds nested `mutcast`; folds directly into `any_origin`/`comptime_origin`/`untracked_origin`; preserves `mutcast` on `static_origin`; pushes inside `origin_union`.
3. **`OriginSubtree`**: `any_origin` absorbs; collapses nested `subtree`; pushes `mutcast` out; distributes inside `origin_union`.
4. **`OriginField` / `OriginElement` / `InteriorOrigin`**: Never wrap `origin_subtree`; push `mutcast` out; distribute inside `origin_union`. `OriginNode.origin_element(base, index: ParamExprId, mut)` models inline aggregate elements (`Tuple`/`VariadicPack`, `#lit.origin.element`, `DIALECT_LIT` tag 31), and Layer 5 `OriginNode.witness_origin` provides the forward-compat trait-abstraction seam gated by `--strict-generic-exclusivity`.
5. **Pure Read-Only `OriginArena.covers_readonly(self, wider, narrower)`**: Zero-mutation structural subsumption across all 14 `OriginNode` variants (mutability subtyping is checked orthogonally via `POC::And(to_mut, from_mut) == to_mut`); `covers` and all sema/Phase 5 callers use `covers_readonly`.
6. **`OriginSet` & `OriginEq`**: `OriginSet` preserves per-element `(OriginMutability, OriginId)` for closure captures; `OriginEq` is legal only in `where` clauses and rejected in `comptime if` once cleanly in Phase 4 (`eval/comptime_cf.mojo`).

---

## 6. De Bruijn Parameterization (`04` §1, `src/mo_check/eval/stage1_fold.mojo`)

1. **Three `ParameterScopeKind` Boundaries**: `TypeSignature` (struct/enum/union/trait/extension headers), `FnTypeGenerator` (`fn` parameter lists), and `Generator` (parameterized `comptime` aliases / combinators).
2. **`ParamIndexRef(depth, index)` vs `ParamDeclRef(DeclId)`**: `ParamIndexRef(0, i)` references the innermost scope; `ParamDeclRef` is valid strictly inside its declaring body and never crosses a generator boundary (`DCRTODS`).
3. **`QuoteNode(ParamExprId)`**: Freezes inner `depth == 0` indices while allowing outer `depth >= 1` (`Self.T`) substitution by incrementing `target_depth + 1` on descent.
4. **Passing Kinds** (`PassingKind` / `ParamPassingMode`): `infer_only` (`//`, keyword-passable) -> `implicit` / `implicit_auto` (synthesized from `(...)`, never user-passable) -> `pos_only` (`/`) -> `pos_or_kw` -> `kw_only` (`*`) -> `variadic_types` (`*Ts`) / `variadic_vals` (`*vals`).

---

## 7. Unified `.mojo` / `.mojoc` Declaration & Package Bridge

Implemented in [`src/mo_check/ir/decls.mojo`](../../src/mo_check/ir/decls.mojo), [`src/mo_check/loader/module_loader.mojo`](../../src/mo_check/loader/module_loader.mojo), [`src/mo_check/loader/bridge_types.mojo`](../../src/mo_check/loader/bridge_types.mojo), [`src/mo_check/loader/decl_bridge.mojo`](../../src/mo_check/loader/decl_bridge.mojo), and [`src/mo_check/eval/sig_finalize.mojo`](../../src/mo_check/eval/sig_finalize.mojo):

- **`DeclKind` (17 variants)**: `module_decl`, `package_decl`, `file_module_decl`, `struct_decl`, `enum_decl`, `union_decl`, `enum_case_decl`, `trait_decl`, `extension_decl`, `fn_decl`, `alias_decl`, `var_decl`, `field_decl`, `param_decl`, `conformance_decl`, `witness_decl`, `import_decl`.
- **`DeclResolvedness` (4 states)**: `unparsed -> unresolved_slot -> signature -> body`.
- **Declaration records**:
  - `DeclEntry`: `kind`, `source_kind` (`mojo_source` | `mojoc_bytecode`), `resolvedness`, `name_sym`, `parent_decl`, `owner_module`, `scope`, `span`, `is_erroneous`, `primary_diag`, `signature_idx`, `body_idx`, `bytecode_handle` (`0` for `.mojo`, bit-63-tagged offset for `.mojoc`).
  - `DeclSignature`: `decl`, `type_id`, `param_decls`, `where_constraints`, `conformances: SliceSpan[ConformanceSpec]`, `members_scope`, `is_public` (`sym_visibility != "private"`), `type_convention` (`memory_only` | `register_passable` | `register_passable_trivial`), `linear_error_msg_sym`, `allow_legacy_any_origin_fields`.
  - `DeclBody`: `decl`, `root_stmt`, `init_expr`, `comptime_value`, `child_decls`, `witness_impls`.
- **Bridge Interfaces**:
  1. `PackageProvider.resolve_module_spec`: enforces **`SourcePackage > Precompiled > SourceModule > SourceDir`** with raw-filename lexicographical tie-break, ignores `.mojoc` inside `SourcePackage`, and merges multi-`-I` `SourceDir` portions.
  2. `PackageProvider.load_package`: returns `PackageHandle(module_id, root_decl, init_scope, nested_modules, spec, alias_of)`, validates `.mojoc` `--namespace` chains, redirects `pkg.sym`/`from pkg import sym` to `init_scope` (`__init__`) while `import pkg.sub` traverses `nested_modules`, deduplicates top-level `.mojoc` thunks/closures, and deduplicates aliased canonical paths.
  3. `DeclMaterializer.resolve_decl_signature` & `materialize_decl_body`: guarantees identical IR for `.mojo` and `.mojoc` declarations, maintains both a per-container mangled MLIR symbol table `(parent_decl, mlir_sym_name_sym) -> DeclId` and demangled lexical `ScopeArena`, and enforces **`ActiveDeclStack`** cycle detection (`.mojoc` re-entry returns success; `.mojo` re-entry emits a cycle error and poisons the decl).
  4. **Acyclic `ComptimeEvalBridge` & Phase 2b `SignatureFinalizer`**: `loader/bridge_types.mojo` defines `trait ComptimeEvalBridge` + `NoopComptimeEvalBridge` (0 `mo_check.eval` imports in `loader/`), while `eval/sig_finalize.mojo` implements `LayeredComptimeEvaluator` and Phase 2b `SignatureFinalizer` (resolving `MetaType`/`type_projection`, `-> ref[...]` origins, `TypeList` subscripts, dependent defaults, and `where` re-lowering before setting `DeclResolvedness.signature`), guaranteeing `DeclSignature` immutability across Phases 3 & 5.

---

## 8. 6-Phase Pipeline Boundaries & `DiagnosticEngine`

### 8.1 Authoritative Phase Contract

| Phase | Name | Inputs | Outputs | Ordering Constraint |
|---|---|---|---|---|
| **Phase 1** | Package Discovery & `.mojoc`/Source Parsing | CLI roots, `-I`, `--max-expr-nesting-depth` (default `1000`), `.mojo`, `.mojoc` | `PackageHandle`s, `FileId`s, `FileAstArena`s, `DeclEntry(unparsed)` | Lazy skeleton scan; `.mojoc` bodies unmaterialized |
| **Phase 2** | Scope & Signature Resolution | `FileAstArena`, `PackageHandle`s, `ComptimeEvalBridge` | `ScopeArena`, immutable Phase 2b-finalized `DeclSignature`s (`eval/sig_finalize.mojo`), De Bruijn refs | Demand-driven; interleaves Phases 3 & 4 |
| **Phase 3** | Bidirectional Inference, `ParamInf` & Traits | Immutable `DeclSignature`s, AST, `ExprDest`, `InferHooks` | Typed AST (`ExprId -> TypeId`), `OverloadSet` (`overload_cand_{state,return}`), `FnWitnessMatcher` (`fn_matching.mojo`), `ConformanceId`s | Demand-driven; interleaves Phases 2 & 4 |
| **Phase 4** | Comptime Folding & Bounded Evaluation | `ParamExprId`, `PValue`, `DeclBody`, `target_env`/`comptime_mem`/`comptime_ffi` | Folded `PValue`s, branch assumptions, `reflect[T]`, `comptime assert` diags (`comptime_dag_*`) | Symbolic SOP/DAG folding + bounded evaluation |
| **Phase 5** | Origins, Exclusivity & Lifetimes | Sealed `imm dm`/`imm arenas` (`sema/phase5_seal.mojo`), `Phase5Scratch` (`lifetimes/scratch.mojo`), pruned concrete `comptime` CFGs, intact `OriginId`s | `O(1)`-indexed `SemanticCFG`, `access_contract`/`place_resolver`/`access_check`, `ExclusivityChecker`, `InteriorOriginTracker`, `InitBitvectorState`/`DestroyMode`, ASAP `__deinit__` diags | **Strictly read-only (`imm dm`), post-pruning & pre-erasure**; checks unpruned parametric `comptime if` arms under `WhereAssumptionSet` |
| **Phase 6** | Diagnostic Rendering | `DiagnosticEngine` | Deduplicated human / JSON v1 diagnostics | Suppresses secondary cascades |

### 8.2 Two-Pool `DiagnosticEngine`, AST-Scoped Cascades & Rules E1–E4 (`src/mo_check/diag/engine.mojo`)

Extracted cleanly out of `IrArenas` (`MojocArenas`) and threaded explicitly as `mut diag` across Phases 1–5 (M8 `299c584`, `1082e42`; zero `diag_shift` or throwaway engines). `DiagnosticEngine` separates permanent `committed` records (`0..N-1`) from stack-reclaimed `spec_records` (`DIAG_SPEC_BIT = 0x4000_0000 | idx`), exposing `emit(...) -> DiagId`, `checkpoint()` / `rollback_and_reclaim(mark)` (`O(1)` `shrink`), `promote_spec_diag(spec_id)`, `reserve_speculative(...)` / `commit_speculative` / `discard_speculative`, `add_note(...)`, and AST-scoped `suppress_secondary_cascades(mut self, stmt_ranges: List[StmtErrorRange])` (M11 `1f8d394`: `E-LEX-*` in tier 0, `collect_stmt_error_ranges` in `syntax/ast.mojo` keeping `diag` strictly acyclic over `ir` only, suppressing `tier == 2` errors inside the same innermost `StmtId` as a `tier == 0` error or with `has_error_child == True`, never suppressing sibling `StmtId`s or `tier <= 1` diagnostics).

- **Rule E1 (Mandatory Primary `DiagId`)**: Constructing `ErrorType(diag_id)` or `ErrorPVal(diag_id)` requires a valid emitted `DiagId`.
- **Rule E2 (Declaration Poisoning)**: Failed decls set `is_erroneous = True` + `primary_diag`; subsequent uses return `ErrorType(primary_diag)` silently.
- **Rule E3 (Overload & Destination Suppression)**: Any `ErrorType` receiver/arg sets `OverloadSet.is_erroneous = True` (suppressing `[undefined-member]`/`[no-matching-overload]`); `ExprDest.reset_for_error` poisons unannotated `var` slots.
- **Rule E4 (Single-Site `where` Attribution)**: When visible candidates fail solely on `where` constraints, report only the constraint failure (plus `else "..."` note) with zero secondary cascades.
