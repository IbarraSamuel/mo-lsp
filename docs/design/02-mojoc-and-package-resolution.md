# 02 — `.mojoc` Ingestion & Package/Symbol Resolution

> **v4 Package Mapping Note:** In `mo-lsp` v4 (sole `bin/mo-check` & `bin/mo-lsp`; legacy `src/mo_check/` removed), the modules specified here live in **`src/mo_v4/mojoc_base/`** (`mpkg.mojo`, `mlir_bytecode.mojo`, `lower.mojo`, `mmap.mojo`, `base_image.mojo`, `dump_golden.mojo`, and 6 `.td`-generated dialect decoders (9 generated files total under `generated/`) produced by `tools/gen_mojoc_decoders.py`) and **`src/mo_v4/resolve/`** (`module_loader.mojo`, `resolver.mojo`, `scope.mojo`) over `src/mo_v4/vfs/fs.mojo` and `src/mo_v4/query_db/engine.mojo`. Runtime `.mojoc` decoding feeds the mmap `MOV4BASE` `FrozenBaseImage` (`BASE_IMAGE_SCHEMA_SALT = "mov4-base-v10"`, `SEC_DECL_META = 31`), replacing historical v3 `MojocSchemaProfile` heuristics and `materializer.mojo`.

This document specifies **Phase 1 (Package Discovery & `.mojoc` Binary Decoding)** and the **Phase 2 (`PackageProvider` / `DeclMaterializer`) bridge** for `mo-check`, targeting stable **Mojo `1.3.0`** (`421b1046`). Concrete implementations live in `src/mo_v4/mojoc_base/` and `src/mo_v4/resolve/`. All IR IDs and declaration contracts follow [`01-architecture-and-ir.md`](01-architecture-and-ir.md) §2 & (historical pre-v4 §7).

---

## 1. `.mojoc` `MPKG` Container & `libzstd` Decompression (`src/mo_v4/mojoc_base/mpkg.mojo`)

### 1.1 `MPKG` V1 & V2 Binary Layout
Matching `MojoPrecompiledFile.h:143-163` and `MojoPrecompiledFile.cpp:106-339` (all multi-byte integers little-endian; strings UTF-8 NUL-terminated):

| Offset | Size | Field | Encoding / Notes |
|---|---|---|---|
| `0..3` | `4` | `magic` | Exact ASCII `"MPKG"` (`0x4D 0x50 0x4B 0x47`). *(Upstream doc typo: `MojoPackageFormat.md:36` prints `"MKPG"`.)* |
| `4` | `1` | `format_version` | `UInt8`: `1` = uncompressed MLIR bytecode, `2` = zstd-compressed MLIR bytecode (current writer always emits `2`). |
| `5..7` | `3` | `reserved` | Writer emits `"..."`; reader skips unconditionally. |
| `8..` | `4 + len + 1` | `mojo_version` | `major: u8`, `minor: u8`, `patch: u16 LE`, `label: utf8 + '\0'`. |
| next | `4 + len + 1` | `modular_version` | `major: u8`, `minor: u8`, `patch: u16 LE`, `label: utf8 + '\0'`. |
| next | `len + 1` | `mlir_checksum` | NUL-terminated ASCII hex SHA-256 (`M::getMojoMlirDialectChecksum()`). |
| next *(V2 only)* | `8` | `uncompressed_size` | `u64 LE` uncompressed MLIR byte length (capped at 2 GiB to fit 31-bit `region_offset`). |
| next | `0..7` | `alignment_padding` | Zero bytes up to `header_size = (bytes_read + 7) & ~7` (computed *after* the `\0` of `mlir_checksum` and V2 `uncompressed_size`: stable release empty label `""` yields `raw=91 -> hdr=96`B [5B pad], `.dev0` yields `raw=101 -> hdr=104`B [3B pad], and `.devYYYYMMDDHH` yields `raw=119 -> hdr=120`B [1B pad]). |
| `header_size..EOF` | rest | `payload` | V2: zstd frame (`0x28 0xB5 0x2F 0xFD`); V1: raw MLIR bytecode. |

### 1.2 `MojoVersion` Ordering, Checksum-First Validation & `libzstd` FFI
- **Label Grammar**: `[{alpha|a|beta|b|rc|c}N][.post[N]][.dev[N]]` ordered as `devN < aN < bN < rcN < release < postN` via 7-tuple `cmp_key`.
- **Checksum-First Gate**:
  - Bypassed when `MOJO_NO_VALIDATE_MOJOPKG` is set or `--ignore-incompatible-precompiled-file-errors` is passed.
  - If `header.mlir_checksum == expected_mlir_checksum`, accept immediately even if `mojo_version` differs (e.g., shipped `1.3.0` `std.mojoc` is built with unstamped `.dev0` label `hdr=104` while user `mojo precompile` emits empty release label `""` `hdr=96`; both share `MOJOC_CHECKSUM_1_3_0_RELEASE = 2ef41474f5cd2051bb61ffdfd1c318f8b7b09938b4a1870a28352629b890ce9d`).
  - On mismatch, emit exact `MojoPrecompiledFile.cpp` version-skew diagnostics (comparing `newer`/`older`/same-version-different-bytecode/missing-version) and advise recreating with `mojo precompile`.
  - Skewed `.mojoc` strict-reject and bypass-framing checks originated in the retired legacy v3 helper `synthetic_mojoc.py` (in v4, archive decoding and 17 negative corruption checks are covered by `tests/v4/unit/test_mojoc_lower.mojo` and `tests/v4/unit/test_base_image.mojo`).
- **Exact Header/Decompression Error Prefixes**: `"invalid Mojo precompiled file '<id>': <invalid magic bytes | invalid header size | read past end of buffer | invalid version encoding | invalid checksum encoding>"`, and `"failed to decompress Mojo precompiled file '<id>': ..."`.
- **`libzstd` FFI (`src/mo_v4/mojoc_base/mpkg.mojo`)**:
  - `_open_zstd_handle()` probes `$CONDA_PREFIX/lib/libzstd.{dylib,so}` -> `/opt/homebrew/lib/libzstd.dylib` (macOS) -> bare `libzstd.{dylib,so.1,so}` via `OwnedDLHandle`.
  - Supports both single-shot `ZSTD_decompress` and streamed `_decompress_zstd_streamed` (`ZSTD_decompressStream`), keeping the source `payload` alive past FFI calls and confining `ImmUnsafeUntrackedOrigin` strictly to the `ZSTD_getErrorName` C `const char*` return boundary.

---

## 2. MLIR `24.0.0git` Bytecode Reader & Dialect Decoders (`src/mo_v4/mojoc_base/`)

Implemented in `src/mo_v4/mojoc_base/mlir_bytecode.mojo`, `lower.mojo`, and TableGen-generated `generated/*_decoder.mojo` / `generated/op_props.mojo` (via `tools/gen_mojoc_decoders.py`).

### 2.1 Stream Header & Primitive Wire Encodings
- **Header**: `"ML\xefR"` (`0x4D 0x4C 0xEF 0x52`), `bytecode_version: PrefixVarInt` (`6`), `producer: cstr` (`"MLIR24.0.0git\0"`).
- **`PrefixVarInt` (NOT LEB128)**: `tz = count_trailing_zeros(b0)`: `tz == 0` -> 1B (`b0 >> 1`); `b0 == 0` -> 9B (`u64 LE`); `1 <= tz <= 7` -> `1 + tz` bytes (`(b0 >> (tz+1)) | (le_u(tz) << (7-tz))`).
- **Derived primitives**: `SignedVarInt` (ZigZag `(u >> 1) ^ -(u & 1)`), `VarIntWithFlag` `(u >> 1, (u & 1) != 0)`, `APInt(width)` (`0` -> 0B, `1..8` -> 1 raw `u8`, `9..64` -> `SignedVarInt`, `>64` -> `n_words` + limbs), `APFloat(sem)`, `StringRef` (index into `kString`), `Blob`, `Bool` (`u8 != 0`), `List`.

### 2.2 All 9 `Section::ID` Layouts & ASM Fallback
Section header: `id_and_align: u8` (`sec_id = b & 0x7F`, `has_align = (b & 0x80) != 0`), `length: VarInt`, optional `align: VarInt` + `0xCB` pad bytes.

| ID | Name | Layout |
|---|---|---|
| `0` | `kString` | `num_strings: VarInt`, **reverse-ordered** lengths `[num_strings-1 .. 0]`, packed NUL-terminated UTF-8 strings. |
| `1` | `kDialect` | Dialects `VarIntWithFlag(name_idx, has_ver)` (+ inline `Section 7` if `has_ver`), then op groups `{dialect_idx, count, count × VarIntWithFlag(op_name_idx, was_registered)}`. |
| `2` | `kAttrType` | Concatenated raw payloads for all attrs then all types. |
| `3` | `kAttrTypeOffset` | `num_attrs`, `num_types`, dialect groupings of `VarIntWithFlag(byte_size, has_custom_encoding)` (cumulative offsets into `kAttrType`). |
| `4` | `kIR` | Top-level virtual root block header `VarIntWithFlag(num_ops=1, has_args=0)` + root `builtin.module`; also nested isolated op regions. |
| `5` | `kResource` | Raw resource blobs referenced from `kResourceOffset`. |
| `6` | `kResourceOffset` | External + per-dialect `(key, offset, kind)` resource indices. |
| `7` | `kDialectVersions` | Embedded inline inside `kDialect` when `has_ver == True`. |
| `8` | `kProperties` | `count: VarInt`, `count × {data_size: VarInt, raw_bytes}`. |

**ASM-String Fallback (`has_custom_encoding == False`)**: Entries encode NUL-terminated MLIR textual assembly in `kAttrType`:
- `!kgen.func_gen_type_builder<...>` -> `TypeKind.func_gen_type_builder(...)`
- `!lit.module<@pkg>` -> `TypeKind.module_type(ModuleId)` (`ModuleType` is omitted from `LITDialectTypes`)
- `#hlcf.*` attrs (`HLCFDialect` registers no `BytecodeDialectInterface`) and non-Mojo attrs (`#kgen.get_target_plugin`, `#kgen.is_refined_type`, `#llvm.*`, `#index.*`, `#nvvm.*`) -> `RawMLIRAttr` / `TypeKind.mlir_opaque_type` (never `Unknown`).

### 2.3 `OpEncodingMask`, Block Args & `O(1)` Lazy Region Skipping
Wire sequence per op: `op_name_idx` -> `op_mask` -> `loc_idx` -> `[0x01 kHasAttrs]` -> `[0x40 kHasProperties]` -> `[0x02 kHasResults]` -> `[0x04 kHasOperands]` -> `[0x08 kHasSuccessors]` -> `[0x20 kHasUseListOrders]` -> `[0x10 kHasInlineRegions: VarIntWithFlag(num_regions, is_isolated)]`.
- Isolated regions (`is_isolated == True`) serialize all `num_regions` inside one nested `Section(4: kIR)`; every op region opens with `(num_blocks, [num_values])`.
- Block header: `VarIntWithFlag(num_ops, has_args)`. When `has_args` in bytecode `v >= 4`, each arg is **`VarIntWithFlag(type_idx, has_loc)`** + optional `loc_idx`, followed by trailing `has_use_list_order: u8`.
- **O(1) Lazy Skip**: All container ops, `lit.fn`, and `kgen.conformance` wrap their body in an isolated `Section(4: kIR)`. Reading header + properties extracts `DeclSignature`; recording `(op_offset, region_offset)` in `DeclEntry.bytecode_handle` and advancing by `sub_len` skips bodies in `O(1)`.

### 2.4 Dialect Bytecode Tag Tables & `MojocSchemaProfile` (Mojo `1.3.0`)
Stable Mojo `1.3.0` shares the exact binary bytecode & ODS schema of the `v2026_12_10` profile (`LITOps.td` changed comments only, updating `MOJOC_CHECKSUM_1_3_0_RELEASE = 2ef41474...` with zero tag/property changes; in historical v3, `resolve_mojoc_schema_profile` selected `v2026_11` vs `v2026_12_10` and was tested by the retired v3 test `test_mojoc_dialects.mojo`, whereas v4 generates decoders deterministically from `modular mojo/v1.3.0` `.td` sources via `tools/gen_mojoc_decoders.py`, tested by `tests/v4/unit/test_td_codegen.mojo` and `tests/v4/unit/test_mojoc_lower.mojo`). Historical v3 `MLIRBytecodeFile` kept resident indices + 1-byte `MojocOpKind` and an evictable `_raw: Optional[List[UInt8]]` buffer, and `MojocArenas.std_symbols` unified `std.mojoc` vs `-I Mojo/stdlib` (in v4, both lower into the shared `CoreIR` / `FrozenBaseImage` + `src/mo_v4/resolve/` prelude). Custom-encoded attrs/types begin with `tag: VarInt` (0-based index in `*DialectBytecode.td`):

- **`builtin`**: Attrs `0..25` (`ArrayAttr`, `DictionaryAttr`, `StringAttr`, ..., `StridedLayoutAttr`); Types `0..35` (`IntegerType`, `IndexType`, `FunctionType`, floats, `MemRef`, `None`, `Tensor`, `Tuple`, vectors, FP8/4/6, `Token`, `Graph`, `MXI8`).
- **`lit` (`LITDialectBytecode.td`, Mojo `1.3.0`)**:
  - **Types (`0..16`)**: `0: TypeCheckErrorType`, `1: UnresolvedType`, `2: EllipsisType`, `3: TypeSignatureType`, `4: StructType`, `5: TraitType`, `6: MetaType`, `7: OriginType`, `8: OriginSetType`, `9: RefType`, `10: RefPackType`, `11: REPLResultRefType`, `12: MagicMLIRAttrType`, `13: MagicMLIROpType`, `14: MagicMLIRTypeType`, `15: MagicMLIRDeferredAttrType`, `16: NameLookupArgWildcardType`.
  - **Attributes (`0..31`)**:
    `0: DenseResourceElementsArrayAttr`, `1: SymbolAttr`, **`2: OriginAccessSetAttr(root: TypedAttr, accesses: TypedAttr[])`**, `3: EllipsisAttr`, **`4: FnOriginMetadataAttr(numImplicitOriginDecls: VarInt, captureOrigins: TypedAttr, definesInteriorOrigins: Bool, nestedOriginAccess: EnumAttr<NestedOriginAccess>[0=Unrestricted,1=ReadOnly,2=ReadNone], accessSets: OriginAccessSetAttr[])`**, `5: DocStringAttr`, `6: UnboundMLIROperationAttr`, `7: UnpackedAttr`, `8: ModuleAttr`, `9: AnyOriginAttr`, `10: OriginEqAttr`, `11: WrappedOriginUnionAttr`, `12: WrappedOriginMutCastAttr`, `13: WrappedOriginFieldAttr`, `14: ImplicitOriginRefAttr`, `15: WrappedOriginSetAttr`, `16: WrappedOriginSetUnionAttr`, `17: UnresolvedAliasValueAttr`, `18: LITStructAttr`, `19: WrappedStructExtractAttr`, `20: RefPackAttr`, `21: TypeConventionAttr`, `22: VarDeclKindAttr`, `23: DeprecationInfoAttr`, `24: UnavailableInfoAttr`, `25: ComptimeOriginAttr`, `26: StaticOriginAttr`, `27: WrappedInteriorOriginAttr`, `28: WrappedOriginSubtreeAttr`, `29: ImplicitConversionKindAttr`, `30: ImportPathAttr`, **`31: WrappedOriginElementAttr(base: TypedAttr, index: TypedAttr, type: OriginType)`**.
- **`kgen` (`KGENDialectBytecode.td`)**:
  - **Types (`0..21`)**: `0: WrappedParamRefType`, `1: WrappedTypeValueType`, `2: NonStructTypeType`, `3: TypeType`, `4: DTypeType`, `5: StringType`, `6: GeneratorType`, `7: FuncType`, `8: FuncLiteralType`, `9: PointerType`, `10: ParamListType`, `11: NoneType`, `12: TargetType`, `13: BuildInfoType`, `14: StructType`, `15: StructInstanceType`, `16: WrappedVariantType`, `17: DeferredType`, `18: MLIRDeferredType`, `19: NeverType`, `20: SIMDType`, `21: WrappedUntaggedUnionType`.
  - **Attributes (`0..83`)**: `ConstraintAttr` (`0`), `ParamList*` (`4..9`), `ParamDeclRefAttr`/`ParamIndexRefAttr` (`12..13`), `DTypeConstantAttr` (`18`), `FuncSymbolAttr` (`19`), `QuoteAttr`/`GeneratorAttr` (`20..21`), `UpcastAttr`/`GetWitnessAttr` (`26..27`), `WrappedParamOperatorAttr` (`30`), `TypeConformsToTraitAttr`/`DowncastAttr` (`44..45`), reflection attrs (`47..62`), `PogMetadataAttr`/`PogListAttr` (`70..71`), `FnMetadataAttr` (`75`: `argConventions` `0..13`, `fnEffects` bits `0=Throws, 1=Async, 5=RefResult, 9=CABI, 10=Unresolved`), `TraitSymbolAttr` (`76`), annotation attrs (`78..81`), `UntaggedUnionAttr` (`82`), `ParamsBindingArrayAttr` (`83`).
- **Supporting dialects**: `pop` (types `0..3`, attrs `0..38`), `co` (`0: CoroutineType`), `interp` (attrs `0..9`), `M` (types `0..1`, attrs `0..7`), `debuginfo` (types `0..8`, attrs `0..5`), `hlcf` (no custom bytecode; ASM attrs + generic op framing).

### 2.5 Alphabetical ODS `Properties` Schemas (15 Signature Ops)
Inherent non-derived attrs serialize strictly alphabetically (`[req]` = `VarInt`, `[opt]` = `VarIntWithFlag`), followed by explicit `Property` fields in ODS declaration order (`src/mo_v4/mojoc_base/generated/op_props.mojo`, generated from `modular` `.td` definitions):

| Op | Alphabetical Inherent Attributes + Trailing `Property` |
|---|---|
| `lit.package` | `[opt] dependencies`, `[opt] docString`, `[opt] externLLVMBitcodeModules`, `[opt] isNamespace`, `[req] sym_name`, `[opt] sym_visibility` |
| `lit.file_module` | `[opt] docString`, `[req] sym_name`, `[opt] sym_visibility` |
| `lit.struct.decl` | `[opt] annotations`, `[req] canonicalTrait`, `[opt] closureThunkKey`, `[opt] copyInit`, `[req] decorators`, `[opt] deprecationInfo`, `[opt] docString`, `[opt] hasStableDecorator`, `[opt] isEnum`, `[opt] isUnion`, `[opt] linearTypeErrorMsg`, `[opt] minAlignment`, `[opt] moveInit`, `[opt] nonmaterializableTarget`, `[req] params`, `[opt] registerPassableConstraint`, `[req] signature`, `[opt] sourceName`, `[opt] stableSinceVersion`, `[req] sym_name`, `[opt] sym_visibility`, `[opt] synthetic`, **`[opt] transparentWrapper`**, `[opt] unavailableInfo`, + `EnumProp<LIT_TypeConvention>:$convention` (`VarInt`) |
| `lit.struct.field` | `[opt] allowLegacyAnyOrigin`, `[opt] annotations`, `[opt] docString`, `[opt] isDocHidden`, `[req] name`, `[req] type` |
| `lit.enum.case` | `[opt] docString`, `[req] name`, `[opt] payloadTypes` |
| `lit.trait.decl` | `[req] canonicalTrait`, `[opt] deprecationInfo`, `[opt] docString`, `[opt] hasStableDecorator`, `[opt] immediateParents`, `[opt] linearTypeErrorMsg`, `[req] params`, `[req] signature`, `[opt] sourceName`, `[opt] stableSinceVersion`, `[req] sym_name`, `[opt] sym_visibility`, `[opt] unavailableInfo`, + `EnumProp<LIT_TypeConvention>:$convention` |
| `lit.extension.decl` | `[opt] canonicalTrait`, `[opt] immediateParents`, `[req] params`, `[req] signature`, `[req] sym_name`, `[opt] sym_visibility`, `[opt] targetStruct`, `[opt] targetStructName` |
| `lit.fn` | `[req] decorators`, `[opt] defaultFnRef`, `[opt] defaultedTraitFn`, `[opt] deprecationInfo`, `[opt] docString`, `[req] exportKind`, `[opt] external`, `[opt] fnArgAttrs`, `[opt] fnAttrs`, `[req] funcTypeGenerator`, `[req] functionType`, `[opt] hasStableDecorator`, `[opt] implicitConversion`, `[opt] inheritedFrom`, `[req] inlineLevel`, `[opt] isStatic`, `[opt] linkageName`, `[opt] namedResult`, `[opt] noDocRequired`, `[req] params`, `[opt] resolvedFullSignature`, `[opt] sourceName`, `[opt] specialFnKind`, `[opt] stableSinceVersion`, `[opt] sym_name`, `[opt] sym_visibility`, `[opt] synthetic`, `[opt] thunkKey`, `[opt] unavailableInfo` |
| `lit.alias.decl` | `[opt] defaultedAssociatedAlias`, `[opt] deprecationInfo`, `[opt] docString`, `[opt] hasDocHiddenDecorator`, `[opt] hasStableDecorator`, `[opt] inheritedFrom`, `[req] paramDecl`, `[opt] stableSinceVersion`, `[opt] unavailableInfo`, `[opt] value` |
| `lit.var.decl` | `[req] kind`, `[req] name`, `[req] paramDecl` *(+ 1 op result `!lit.ref`)* |
| `lit.import` | `[req] modulePath`, `[req] sym_name`, `[opt] sym_visibility` |
| `lit.unresolved_import` | `[opt] declName`, `[opt] declNameLoc`, `[req] importName`, `[opt] importNameLoc`, `[req] modulePath` |
| `lit.unresolved_wildcard_import` | `[req] modulePath` |
| `kgen.conformance` | `[req] constraint`, `[opt] immediateParents`, `[req] traitSymbol` |
| `kgen.witness` | `[req] sym_name`, `[opt] sym_visibility`, `[req] value` |

---

## 3. Two-Stage Lazy Materialization (historical v3 design; v4 `src/mo_v4/mojoc_base/{lower,base_image}.mojo`)

- **Top-Level Thunks & Closures**: `load_package` unwraps leading `lit.package(isNamespace=True)` wrappers and deduplicates sibling top-level `lit.fn` (`thunkKey`), `lit.struct.decl` (`closureThunkKey`), and `"##__mojo_closure__##"` into `TopLevelModule`.
- **`bytecode_handle: UInt64` Packing**: `0` = `.mojo_source`; `.mojoc_bytecode` sets bit 63 (`SENTINEL_BIT`), bits `32..62` = `region_offset` (up to 2 GiB), bits `0..31` = `op_header_offset`.
- **Dual Lookup**: Maintains per-container mangled MLIR symbol table `(container_decl, mlir_sym_name_sym) -> DeclId` alongside demangled lexical `ScopeArena` (`sourceName`, `demangle_parameter_name`, `"extension:<Target>"`). Cross-boundary `.mojoc -> .mojo_source` lookups resolve source container child signatures before querying the MLIR symbol table.
- **Stage 1 (`resolve_decl_signature`: `unparsed -> signature`)**: Checks `ActiveDeclStack` (`.mojoc` cycle returns success; `.mojo` cycle emits diagnostic & poisons), decodes ODS signature properties and walks referenced `SymbolRefAttr`s **without** opening `lit.fn` body regions.
- **Stage 2 (`materialize_decl_body`: `signature -> body`)**: Materializes `dependencies` first on `package_decl`, seeks to `region_offset` in `O(1)`, inflates immediate children (or `fn_decl` body ops), walks `kgen.conformance` witnesses at **`signature`-only depth** (`walk_signatures_only`), and caches `BytecodeRefWalker` visits only on uninterrupted success. *(P0 fix: only mark `DeclResolvedness.body` after `set_body` succeeds; use `active_decls` for cycle breaking.)*
- **Decode-Once `FrozenArc[BaseImage]` (v4 `src/mo_v4/mojoc_base/base_image.mojo`)**: Replaces v3's `workspace_base.mojo` (`FrozenArc[WorkspaceBase]`): v4 lowers `std.mojoc` once per checksum into an atomic mmap-backed `MOV4BASE` `.moimg` image (`FrozenBaseImage`, wrapped in `src/mo_v4/base/sync.mojo:FrozenArc`) shared read-only across queries and LSP requests.

---

## 4. Package Discovery & Namespace Resolution (`src/mo_v4/resolve/module_loader.mojo`)

1. **Precedence**: `source_package` (`dir/__init__.mojo`) `< precompiled` (`name.mojoc`) `< source_module` (`name.mojo`/`.🔥`) `< source_dir` (plain namespace dir). Equal kinds break ties lexicographically on **raw filename** before symlink canonicalization. Per Mojo `1.3.0`, plain non-package subdirectories act only as namespace chains and are not searched for bare module names; precompiled packages expose the exact same non-leaking symbol surface as source packages.
2. **Search Order**: `auto_import_dirs` (`-I` roots) -> `working_dir` (main entry file walked upward via `outside_source_packages`) -> `include_dirs`. Submodules inside a `source_package` ignore all `.mojoc` candidates (`is_inside_source_package`).
3. **Multi-Root `SourceDir` Merging**: Collects `SourceDir` portions across all roots deduplicated by `canonical_path`. Closed candidates dominate `source_dir`; `>= 2` closed candidates across portions emit `"ambiguous import '<sub_name>': found ..."`.
4. **`.mojoc` Mount Validation**: A `.mojoc` may mount only at `TopLevelModule` or directly under a `SourceDir` matching its `PackageOp(isNamespace=True)` wrapper chain; mismatches emit `"precompiled package '<path>' was built to be imported as '...', not as '...'"` or `"must be imported directly from an import root"`.
5. **`PackageHandle` & `__init__` Redirect**:
   - `source_package` / `precompiled`: `init_scope` = `__init__` scope, `nested_modules` = sibling modules/subpackages. `pkg.sym` / `from pkg import sym` redirects to `init_scope` (falling back to `try_import_sub_module`), while `import pkg.sub` traverses `nested_modules` directly.
   - `source_module`: `init_scope` = own scope, `nested_modules` = empty. `source_dir`: `init_scope` = `INVALID`, access strictly via `nested_modules`.
   - **Dual `selfReferential` guard** inside `__init__.mojo`: skips recursive `__init__` lookup during body/binding resolution and falls through to `try_import_sub_module`.
6. **Canonical Aliasing, Dependency Edges, `FileSystem` Trait / `VfsStore` & Incremental Query Overlay**: Duplicate canonical paths alias the first mount (`PackageHandle.alias_of`) with a warning + note. `dep_edges` records edges to imported targets and every ancestor `__init__.mojo`. All filesystem access in `src/mo_v4/resolve/module_loader.mojo` routes through the `FileSystem` trait (`src/mo_v4/vfs/fs.mojo:414`) and `VfsStore` (`src/mo_v4/vfs/fs.mojo:903`), replacing historical v3 `FileSystemProvider`, so editor overlays shadow disk seamlessly. Incremental signature caching and invalidation live in `src/mo_v4/sig/` and `src/mo_v4/query_db/engine.mojo` (replacing historical v3 `loader/sig_overlay.mojo` and `workspace/db.mojo`). Remaining diagnostics cover self-import, relative imports from top-level / exceeding depth, and missing `std.{runtime,gpu,algorithm}` migration hint (`from max.<module>`).
