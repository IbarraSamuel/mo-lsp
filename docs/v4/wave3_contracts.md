# Wave 3 Contracts: `mo_v4.core_ir` & `mo_v4.mojoc_base`

> **Historical Milestone Snapshot (Wave 3 Contract, 2026-12-23):** Point-in-time interface contract drafted during Wave 3 bring-up. Legacy `src/mo_check/` (referenced below as adaptation source) has since been deleted, and the schema salt is now `mov4-base-v8` (`SEC_DECL_META = 31`). See [`correctness_delivery.md`](correctness_delivery.md), [`benchmarks.md`](benchmarks.md), and [`README.md`](../../README.md) for current state.

All subpackages live under pure-namespace `src/mo_v4/`.
Layer DAG: `base` -> `core_ir` -> `mojoc_base`.

## Rules (from Opus v4 spec & S0/S2 lessons)
- Zero `mojo_source` vs `mojoc_bytecode` branches outside `mojoc_base/`.
- Zero hand-written `MojocSchemaProfile` version heuristics in `mojoc_base/` — drive decoding from `tools/gen_mojoc_decoders.py` generated from `modular` (`mojo/v1.3.0`) `.td` definitions.
- Every `mojo build` / `mojo precompile` uses `flock /tmp/mo_v4_compile.lock` (or `tools/v4_test.py`). NEVER use `-O0`.
- Follow Mojo 1.3.0 `--Werror` rules from Wave 2: `ptr[unsafe_offset=i]`, `def __init__(out self, *, deinit move: Self):`, `def __deinit__(deinit self):`, explicit `err.copy()` in `except err:`, no unused initial assignments, avoid leaking untracked pointers past owning struct lifetime.

## `mo_v4.core_ir` Public Surface (`src/mo_v4/core_ir/__init__.mojo`)
- `origins.mojo`:
  - Two-tier `OriginTier` (`TIER_BASE = 0`, `TIER_BODY_LOCAL = 1`), bit-tagged `OriginRef` (`UInt32`: bit 31 = tier, bits 0..30 = index), `OriginMutability` (`IMM = 0`, `MUT = 1`), `OriginKind` (`EMPTY`, `STATIC`, `EXTERNAL`, `UNTRACKED`, `ANY`, `PARAM`, `BINDING`, `INTERIOR`, `UNION`, `ORIGIN_ELEMENT`, `WITNESS_ORIGIN`), `OriginRecord`, `OriginTable` (read-only base lookup + query-local mutable body-local arena; ZERO global cloning!).
- `param_expr.mojo`:
  - `ParamOpKind` constants covering integer/bool/float/dtype/string/tuple/list/struct/param_ref/debruijn/binary/unary/cmp/select/apply/unknown_symbolic.
  - `ParamExprNode` (compact flat node with opcode, operands, payload `Int64`/`UInt64`, `SymId`/`DeclId` refs).
  - `ParamExprStore`: flat interned DAG with canonicalization (constant folding, SOP normalization for additive/multiplicative linear combinations, De Bruijn bound-param indexing, structural hash-consing) — matches `Mojo/include/Mojo/KGENDialect/{KGENParameters.h,PropositionFold.h}`.
- `types.mojo`:
  - `CoreTypeKind` constants (`VOID`, `NEVER`, `INT_LITERAL`, `FLOAT_LITERAL`, `STRING_LITERAL`, `BOOL`, `INT`, `SIMD`, `FLOAT`, `DTYPE`, `STRUCT`, `TRAIT`, `ALIAS_REF`, `FN`, `REF`, `REF_PACK`, `POINTER`, `TUPLE`, `ARRAY`, `LIST_TYPE`, `UNION`, `ENUM`, `META_TYPE`, `ORIGIN`, `ORIGIN_SET`, `MODULE`, `TYPE_PARAM`, `VARIADIC_PACK`, `ERROR_TYPE`).
  - **Alias preservation**: `ALIAS_REF` stores `(alias_decl: DeclId, name_sym: SymId, expanded: TypeId)` so printing `'Int'` shows `'Int'`, NOT `'SIMD[DType.int64, 1]'`!
  - **Single canonical `ErrorType`**: `ERROR_TYPE_ID = TypeId(0)` is interned ONCE. Error provenance (`ErrorType -> DiagId`) lives in an out-of-band `ErrorProvenanceTable` so diagnostic errors NEVER pollute the type interner!
  - `CoreTypeRecord`, `CoreTypeStore` (interned, hash-consed, preserves alias names).
- `ir_ops.mojo`:
  - `CoreDialect` (`DIALECT_BUILTIN`, `DIALECT_LIT`, `DIALECT_KGEN`, `DIALECT_POP`, `DIALECT_HLCF`, `DIALECT_CO`, `DIALECT_INTERP`).
  - `CoreOpKind`: compact `UInt16` enum covering `lit.fn`, `lit.struct`, `lit.trait`, `lit.alias`, `lit.global`, `lit.extension`, `lit.call`, `lit.ref`, `lit.load`, `lit.store`, `lit.return`, `lit.yield`, `lit.cast`, `lit.getattr`, `lit.setattr`, `kgen.param.constant`, `kgen.param.decl_ref`, `kgen.param.apply`, `kgen.param.call`, `kgen.param.assert`, `hlcf.comptime.if`, `hlcf.comptime.for`, `hlcf.comptime.while`, `hlcf.comptime.match`, `hlcf.runtime.if`, `hlcf.runtime.while`, `hlcf.runtime.for`, `pop.*`, `co.*`, `interp.*`, `UNKNOWN_OP`.
  - `ArgConvention` (`READ`, `MUT`, `VAR`, `OUT`, `DEINIT`, `REF`, `IMM_REF`, `MUT_REF`, `OWNED`), `ParamSpec`, `ArgSpec`, `FieldSpec`, `ConstraintSpec`, `ConformanceSpec`.
  - `CoreDeclKind` (`PACKAGE`, `MODULE`, `STRUCT`, `TRAIT`, `FN`, `ALIAS`, `GLOBAL`, `EXTENSION`, `FIELD`, `ENUM`, `UNION`).
  - `CoreDecl`, `CoreOp`, `CoreBlock`, `CoreRegion`, `CoreModule` (flat arena-indexed SSA/region IR shared identically by `.mojoc` and `.mojo` lowering).
- `flat_format.mojo`:
  - Magic `MOV4BASE` (8 bytes), `FLAT_FORMAT_VERSION = 1`, 64-byte alignment (`FLAT_ALIGN = 64`).
  - 256-byte `BaseImageHeader`: magic, format_version, flags, toolchain_hash (64b), source_checksum (64b), payload_checksum (64b), total_bytes (64b), section_count (32b), reserved, section directory entries `(kind, offset, byte_len, count, elem_size)`.
  - Fixed POD section record structs (`FlatStringEntry`, `FlatModuleRecord`, `FlatDeclRecord`, `FlatParamRecord`, `FlatArgRecord`, `FlatFieldRecord`, `FlatConstraintRecord`, `FlatConformanceRecord`, `FlatTypeRecord`, `FlatOriginRecord`, `FlatParamExprRecord`, `FlatOpRecord`, `FlatNameIndexEntry`, `FlatConformanceIndexEntry`) with deterministic encoding, header validation, and 4-lane stripe checksum (matching S0 `spike-mmap`).

## `mo_v4.mojoc_base` Module Split
- `generated/` (owned by `v4-td-codegen`, generated by `tools/gen_mojoc_decoders.py`):
  - `dialect_ids.mojo`, `lit_decoder.mojo`, `kgen_decoder.mojo`, `pop_decoder.mojo`, `co_decoder.mojo`, `hlcf_decoder.mojo`, `interp_decoder.mojo`, `op_props.mojo`, `__init__.mojo`.
  - Every generated file includes `// generated by tools/gen_mojoc_decoders.py from modular mojo/v1.3.0`.
- `mpkg.mojo` & `mlir_bytecode.mojo` & `lower.mojo` (owned by `v4-mojoc-reader`):
  - `mpkg.mojo`: MPKG v1/v2 + `libzstd` FFI reader adapted from `src/mo_check/mojoc/mpkg.mojo` onto `mo_v4.base`.
  - `mlir_bytecode.mojo`: MLIR24 section + varint bytecode reader adapted from `src/mo_check/mojoc/mlir_bytecode.mojo`.
  - `lower.mojo`: `lower_mojoc_to_core_ir(...) -> CoreModule` driven directly by `mo_v4.mojoc_base.generated.*`.
- `mmap.mojo` & `base_image.mojo` & `dump_golden.mojo` & `__init__.mojo` (owned by `v4-base-image`):
  - `mmap.mojo`: RAII non-copyable `MmapRegion` + `open_readonly(path, verify_checksum=False)` (promoted from S0 `spike-mmap`, immediate `close(fd)`, portable Linux/macOS flags).
  - `base_image.mojo`: `BaseImageBuilder` (decodes `.mojoc` -> flat `MOV4BASE` image written atomically via temp+fsync+rename to `~/.cache/mo-lsp/base_<ver>_<sha>.moimg`) and `FrozenBaseImage` (zero-copy `MmapRegion` wrapped in `FrozenArc`, precomputed module/name/conformance indices, `HIGH` durability).
  - `dump_golden.mojo`: `dump_base_image_golden_json(img) -> String` (plus runnable standalone entrypoint `cmd` or `main` helper) outputting JSON compatible with `tools/v4_oracles/mojodoc_golden.py compare`.
