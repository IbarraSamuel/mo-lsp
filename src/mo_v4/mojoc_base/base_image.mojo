"""Flat `MOV4BASE` v1 base image builder and zero-copy `FrozenBaseImage` reader.

Layer: `mo_v4.mojoc_base` (depends only on `mo_v4.base` and `mo_v4.core_ir`).

Design:
- `BaseImageBuilder` serializes a `mo_v4.core_ir.CoreModule` into the exact
  64-byte-aligned `MOV4BASE` v1 binary layout with:
  - Sorted `FlatNameIndexEntry` table ordered by `(name_hash, module_id, name_sym, decl_id)`
    for O(log N) per-module and global overload-aware name lookups.
  - Sorted `FlatConformanceIndexEntry` table ordered by `(subject_decl, trait_decl, conformance_idx)`
    for O(log N) exact conformance checks and zero-copy per-subject spans.
  - 4-lane stripe checksum matching S0 `spikes/s0_mmap_base/spike_mmap.mojo`.
  - Atomic write (`temp` + `fsync` + `close` + `rename`) to
    `<cache_dir>/base_<ver>_<sha>.moimg` (default `~/.cache/mo-lsp/`).
- `FrozenBaseImage` wraps an `MmapRegion` inside `mo_v4.base.FrozenArc`
  (zero retained file descriptors, `HIGH` durability, eager header/section
  validation, optional `verify_checksum=False` default) and returns zero-copy
  `Span` / `StringSpan` views tied to `ImmOrigin(o)`.
"""

from std.collections import Dict, List, Optional, Set
from std.ffi import c_int
from std.memory import ImmPointer, MutPointer
from std.os import abort
from std.sys import size_of

from mo_v4.base import (
    DeclId,
    FNV1A_64_OFFSET_BASIS,
    FileId,
    FrozenArc,
    INVALID_RAW_ID,
    ModuleId,
    SymId,
    TypeId,
    fnv1a_64,
    fnv1a_64_extend,
    fnv1a_64_u32,
    fnv1a_64_u64,
)
from mo_v4.core_ir import (
    ArgSpec,
    BaseImageHeader,
    BlockId,
    ConformanceSpec,
    ConstraintSpec,
    CoreBlock,
    CoreDecl,
    CoreDeclKind,
    CoreDeclMeta,
    CoreImportRecord,
    CoreModule,
    CoreModuleEntry,
    CoreOp,
    CoreRegion,
    CoreTypeKind,
    CoreTypeRecord,
    DECL_FLAG_EXTERNAL,
    ERROR_TYPE_ID,
    FLAT_ALIGN,
    FLAT_FLAG_LITTLE_ENDIAN,
    FLAT_FORMAT_VERSION,
    FLAT_HEADER_SIZE,
    FLAT_MAGIC,
    FLAT_SECTION_DESC_SIZE,
    FieldSpec,
    FlatArgRecord,
    FlatBlockRecord,
    FlatConformanceIndexEntry,
    FlatConformanceRecord,
    FlatConstraintRecord,
    FlatDeclMetaRecord,
    FlatDeclRecord,
    FlatFieldRecord,
    FlatImportRecord,
    FlatModuleRecord,
    FlatNameIndexEntry,
    FlatOpRecord,
    FlatOriginRecord,
    FlatParamExprRecord,
    FlatParamRecord,
    FlatRegionRecord,
    FlatSectionDesc,
    FlatStringEntry,
    FlatTypeRecord,
    FlatValidationError,
    OpId,
    OriginKind,
    OriginRecord,
    OriginRef,
    OriginTable,
    ParamExprId,
    ParamExprNode,
    ParamOpKind,
    ParamSpec,
    RegionId,
    SEC_ARGS,
    SEC_BLOCKS,
    SEC_BLOCK_ARGS,
    SEC_BLOCK_OPS,
    SEC_CONFORMANCES,
    SEC_CONFORMANCE_INDEX,
    SEC_CONSTRAINTS,
    SEC_DECLS,
    SEC_DECL_META,
    SEC_FIELDS,
    SEC_IMPORTS,
    SEC_MODULES,
    SEC_NAME_INDEX,
    SEC_OPERANDS,
    SEC_OPS,
    SEC_OP_REGIONS,
    SEC_ORIGINS,
    SEC_ORIGIN_MEMBERS,
    SEC_PARAMS,
    SEC_PARAM_EXPRS,
    SEC_PARAM_EXPR_ARGS,
    SEC_REGIONS,
    SEC_REGION_BLOCKS,
    SEC_RESULT_VALUES,
    SEC_STRINGS,
    SEC_STRING_ENTRIES,
    SEC_TYPES,
    SEC_TYPE_CHILDREN,
    SEC_TYPE_PARAM_ARGS,
    SEC_VALUE_ORIGINS,
    SEC_VALUE_TYPES,
    TYPE_FLAG_ASYNC,
    TYPE_FLAG_RAISES,
    TYPE_FLAG_UNSIGNED,
    ValueId,
    align_up_64,
    compute_flat_image_checksum,
    validate_flat_image,
)
from mo_v4.mojoc_base.generated import MODULAR_SOURCE_TAG
from mo_v4.mojoc_base.mmap import (
    MADV_RANDOM,
    MADV_SEQUENTIAL,
    MADV_WILLNEED,
    MmapError,
    MmapRegion,
    atomic_write_file,
    ensure_dir_all,
    posix_getenv,
)
from mo_v4.mojoc_base.mpkg import MPKGHeader, canonicalize_mojoc_path


# Durability level matching `mo_v4.query_db.Durability.HIGH` / `mo_v4.vfs.Durability.HIGH`
# without introducing a cross-layer dependency outside `base -> core_ir -> mojoc_base`.
comptime BASE_IMAGE_DURABILITY_HIGH: UInt8 = UInt8(2)

# Total canonical section directory entries emitted by `BaseImageBuilder`.
comptime BASE_IMAGE_SECTION_COUNT: Int = 31

# Error categories for `BaseImageError`.
comptime BASE_ERR_NONE: Int32 = Int32(0)
comptime BASE_ERR_MMAP: Int32 = Int32(1)
comptime BASE_ERR_VALIDATION: Int32 = Int32(2)
comptime BASE_ERR_IO: Int32 = Int32(3)


struct BaseImageError(Copyable, Movable, Writable):
    """Error raised while building, writing, opening, or validating a base image.
    """

    var kind: Int32
    var code: Int32
    var sys_errno: Int32
    var detail: String

    def __init__(
        out self,
        kind: Int32,
        code: Int32,
        sys_errno: Int32 = 0,
        detail: String = "",
    ):
        self.kind = kind
        self.code = code
        self.sys_errno = sys_errno
        self.detail = detail

    @staticmethod
    def from_mmap(err: MmapError) -> Self:
        return Self(BASE_ERR_MMAP, err.code, err.sys_errno, String(err))

    @staticmethod
    def from_validation(err: FlatValidationError) -> Self:
        return Self(BASE_ERR_VALIDATION, err.code, 0, String(err))

    def write_to(self, mut writer: Some[Writer]):
        var tag = "BASE_ERR_UNKNOWN"
        if self.kind == BASE_ERR_NONE:
            tag = "OK"
        elif self.kind == BASE_ERR_MMAP:
            tag = "BASE_ERR_MMAP"
        elif self.kind == BASE_ERR_VALIDATION:
            tag = "BASE_ERR_VALIDATION"
        elif self.kind == BASE_ERR_IO:
            tag = "BASE_ERR_IO"
        writer.write(tag, "(code=", self.code, ", errno=", self.sys_errno, ")")
        if self.detail.byte_length() > 0:
            writer.write(": ", self.detail)


# ===-----------------------------------------------------------------------===#
# Cache path utilities
# ===-----------------------------------------------------------------------===#


def format_hex_u64(v: UInt64) -> String:
    """Format a 64-bit integer as 16 lowercase hexadecimal characters."""
    var digits = "0123456789abcdef"
    var db = digits.as_bytes()
    var buf = List[UInt8](capacity=16)
    for shift in range(15, -1, -1):
        var nib = Int((v >> UInt64(shift * 4)) & UInt64(0xF))
        buf.append(db[nib])
    var out = String()
    out.write(StringSpan(unsafe_from_utf8=Span(buf)))
    return out^


def sanitize_version_token(ver: String) -> String:
    """Restrict a version string to filesystem-safe `[A-Za-z0-9._-]` chars."""
    var raw = ver.as_bytes()
    if len(raw) == 0:
        return String("unknown")
    var out = List[UInt8](capacity=len(raw))
    for i in range(len(raw)):
        var b = raw[i]
        var is_alpha = (b >= UInt8(ord("a")) and b <= UInt8(ord("z"))) or (
            b >= UInt8(ord("A")) and b <= UInt8(ord("Z"))
        )
        var is_digit = b >= UInt8(ord("0")) and b <= UInt8(ord("9"))
        var is_punct = (
            b == UInt8(ord(".")) or b == UInt8(ord("_")) or b == UInt8(ord("-"))
        )
        if is_alpha or is_digit or is_punct:
            out.append(b)
        else:
            out.append(UInt8(ord("_")))
    var s = String()
    s.write(StringSpan(unsafe_from_utf8=Span(out)))
    return s^


def default_cache_dir() -> String:
    """Resolve `<XDG_CACHE_HOME>/mo-lsp` or `~/.cache/mo-lsp`."""
    var xdg = posix_getenv("XDG_CACHE_HOME")
    if xdg.byte_length() > 0:
        return String(xdg, "/mo-lsp")
    var home = posix_getenv("HOME")
    if home.byte_length() > 0:
        return String(home, "/.cache/mo-lsp")
    return String("/tmp/mo-lsp-cache")


def base_image_cache_path(
    toolchain_ver: String,
    source_sha: UInt64,
    cache_dir: String = "",
) -> String:
    """Compute `<cache_dir>/base_<ver>_<sha>.moimg`."""
    var dir = cache_dir if cache_dir.byte_length() > 0 else default_cache_dir()
    var ver = sanitize_version_token(toolchain_ver)
    var hex = format_hex_u64(source_sha)
    if dir.byte_length() > 0 and dir.as_bytes()[dir.byte_length() - 1] == UInt8(
        ord("/")
    ):
        return String(dir, "base_", ver, "_", hex, ".moimg")
    return String(dir, "/base_", ver, "_", hex, ".moimg")


# ===-----------------------------------------------------------------------===#
# Sorting helpers (iterative O(N log N) heapsort, zero recursion)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _name_entry_less(a: FlatNameIndexEntry, b: FlatNameIndexEntry) -> Bool:
    if a.name_hash != b.name_hash:
        return a.name_hash < b.name_hash
    if a.module_id != b.module_id:
        return a.module_id < b.module_id
    if a.name_sym != b.name_sym:
        return a.name_sym < b.name_sym
    return a.decl_id < b.decl_id


def _sift_down_name(mut items: List[FlatNameIndexEntry], start: Int, end: Int):
    var root = start
    while True:
        var child = root * 2 + 1
        if child >= end:
            break
        if child + 1 < end and _name_entry_less(items[child], items[child + 1]):
            child += 1
        if _name_entry_less(items[root], items[child]):
            var tmp = items[root]
            items[root] = items[child]
            items[child] = tmp
            root = child
        else:
            break


def _sort_name_index(mut items: List[FlatNameIndexEntry]):
    var n = len(items)
    if n <= 1:
        return
    for start in range((n - 2) // 2, -1, -1):
        _sift_down_name(items, start, n)
    for end in range(n - 1, 0, -1):
        var tmp = items[0]
        items[0] = items[end]
        items[end] = tmp
        _sift_down_name(items, 0, end)


@inline(.always)
def _conf_entry_less(
    a: FlatConformanceIndexEntry, b: FlatConformanceIndexEntry
) -> Bool:
    if a.subject_decl != b.subject_decl:
        return a.subject_decl < b.subject_decl
    if a.trait_decl != b.trait_decl:
        return a.trait_decl < b.trait_decl
    return a.conformance_idx < b.conformance_idx


def _sift_down_conf(
    mut items: List[FlatConformanceIndexEntry], start: Int, end: Int
):
    var root = start
    while True:
        var child = root * 2 + 1
        if child >= end:
            break
        if child + 1 < end and _conf_entry_less(items[child], items[child + 1]):
            child += 1
        if _conf_entry_less(items[root], items[child]):
            var tmp = items[root]
            items[root] = items[child]
            items[child] = tmp
            root = child
        else:
            break


def _sort_conf_index(mut items: List[FlatConformanceIndexEntry]):
    var n = len(items)
    if n <= 1:
        return
    for start in range((n - 2) // 2, -1, -1):
        _sift_down_conf(items, start, n)
    for end in range(n - 1, 0, -1):
        var tmp = items[0]
        items[0] = items[end]
        items[end] = tmp
        _sift_down_conf(items, 0, end)


@inline(.always)
def _import_entry_less(a: FlatImportRecord, b: FlatImportRecord) -> Bool:
    if a.module_id != b.module_id:
        return a.module_id < b.module_id
    if a.export_name_sym != b.export_name_sym:
        return a.export_name_sym < b.export_name_sym
    if a.source_module_sym != b.source_module_sym:
        return a.source_module_sym < b.source_module_sym
    if a.source_name_sym != b.source_name_sym:
        return a.source_name_sym < b.source_name_sym
    if a.relative_level != b.relative_level:
        return a.relative_level < b.relative_level
    return a.flags < b.flags


def _sift_down_import(mut items: List[FlatImportRecord], start: Int, end: Int):
    var root = start
    while True:
        var child = root * 2 + 1
        if child >= end:
            break
        if child + 1 < end and _import_entry_less(
            items[child], items[child + 1]
        ):
            child += 1
        if _import_entry_less(items[root], items[child]):
            var tmp = items[root]
            items[root] = items[child]
            items[child] = tmp
            root = child
        else:
            break


def _sort_imports(mut items: List[FlatImportRecord]):
    var n = len(items)
    if n <= 1:
        return
    for start in range((n - 2) // 2, -1, -1):
        _sift_down_import(items, start, n)
    for end in range(n - 1, 0, -1):
        var tmp = items[0]
        items[0] = items[end]
        items[end] = tmp
        _sift_down_import(items, 0, end)


def _sift_down_decl_meta(
    mut items: List[FlatDeclMetaRecord], start: Int, end: Int
):
    var root = start
    while True:
        var child = root * 2 + 1
        if child >= end:
            break
        if child + 1 < end and items[child].decl_id < items[child + 1].decl_id:
            child += 1
        if items[root].decl_id < items[child].decl_id:
            var tmp = items[root]
            items[root] = items[child]
            items[child] = tmp
            root = child
        else:
            break


def _sort_decl_metas(mut items: List[FlatDeclMetaRecord]):
    var n = len(items)
    if n <= 1:
        return
    for start in range((n - 2) // 2, -1, -1):
        _sift_down_decl_meta(items, start, n)
    for end in range(n - 1, 0, -1):
        var tmp = items[0]
        items[0] = items[end]
        items[end] = tmp
        _sift_down_decl_meta(items, 0, end)


@inline(.always)
def _conformance_key_hash(subject_decl: UInt32, trait_decl: UInt32) -> UInt64:
    var h = fnv1a_64_u32(FNV1A_64_OFFSET_BASIS, subject_decl)
    return fnv1a_64_u32(h, trait_decl)


# ===-----------------------------------------------------------------------===#
# Low-level POD copy helper into flat byte buffer
# ===-----------------------------------------------------------------------===#


def _write_pod_list[
    T: TrivialRegisterPassable
](buf_base: Int, offset: Int, items: List[T]):
    var dst = MutPointer[T, MutUnsafeUntrackedOrigin](
        unsafe_from_address=buf_base + offset
    )
    for i in range(len(items)):
        dst[unsafe_offset=i] = items[i]


def _write_u8_slice(buf_base: Int, offset: Int, items: List[UInt8]):
    var dst = MutPointer[UInt8, MutUnsafeUntrackedOrigin](
        unsafe_from_address=buf_base + offset
    )
    for i in range(len(items)):
        dst[unsafe_offset=i] = items[i]


# ===-----------------------------------------------------------------------===#
# BaseImageBuilder
# ===-----------------------------------------------------------------------===#


struct BaseImageBuilder:
    """Serializes a `CoreModule` into a 64B-aligned `MOV4BASE` v1 flat image."""

    @staticmethod
    def build_bytes(
        module: CoreModule,
        toolchain_hash: UInt64 = UInt64(0),
        source_checksum: UInt64 = UInt64(0),
    ) -> List[UInt8]:
        """Build a deterministic `MOV4BASE` v1 image in memory from `module`."""
        # 1. Flatten string interner blob + descriptors.
        var str_count = len(module.strings)
        var str_bytes = List[UInt8]()
        var str_entries = List[FlatStringEntry](capacity=str_count)
        for i in range(str_count):
            var s = module.resolve_str(SymId(UInt32(i)))
            var sb = s.as_bytes()
            var off = UInt32(len(str_bytes))
            var n = UInt32(len(sb))
            var h = fnv1a_64(sb)
            for k in range(len(sb)):
                str_bytes.append(sb[k])
            str_entries.append(
                FlatStringEntry(offset=off, byte_len=n, hash64=h)
            )

        # 2. Convert modules & declarations 1:1 preserving all IDs.
        var mod_records = List[FlatModuleRecord](capacity=len(module.modules))
        for i in range(len(module.modules)):
            var m = module.modules[i]
            mod_records.append(
                FlatModuleRecord(
                    module_id=m.module_id.raw,
                    name_sym=m.name.raw,
                    qualified_name_sym=m.qualified_name.raw,
                    parent_module=m.parent_module.raw,
                    file_id=m.file_id.raw,
                    decl_start=m.decl_start,
                    decl_count=m.decl_count,
                    flags=m.flags,
                )
            )

        var decl_records = List[FlatDeclRecord](capacity=len(module.decls))
        var name_index = List[FlatNameIndexEntry](capacity=len(module.decls))
        for i in range(len(module.decls)):
            var d = module.decls[i]
            decl_records.append(
                FlatDeclRecord(
                    decl_id=d.decl_id.raw,
                    kind=d.kind.code,
                    visibility=d.visibility,
                    reserved0=d.reserved,
                    flags=d.flags,
                    name_sym=d.name.raw,
                    qualified_name_sym=d.qualified_name.raw,
                    module_id=d.module_id.raw,
                    parent_decl=d.parent_decl.raw,
                    type_id=d.type_id.raw,
                    return_type=d.return_type.raw,
                    raises_type=d.raises_type.raw,
                    value_expr=d.value_expr.raw,
                    param_start=d.param_start,
                    param_count=d.param_count,
                    arg_start=d.arg_start,
                    arg_count=d.arg_count,
                    field_start=d.field_start,
                    field_count=d.field_count,
                    constraint_start=d.constraint_start,
                    constraint_count=d.constraint_count,
                    conformance_start=d.conformance_start,
                    conformance_count=d.conformance_count,
                    body_region=d.body_region.raw,
                    span_start=d.span_start,
                    span_end=d.span_end,
                    file_id=d.file_id.raw,
                    reserved1=UInt32(0),
                )
            )
            var nh = UInt64(0)
            if d.name.is_valid() and Int(d.name.raw) < len(str_entries):
                nh = str_entries[Int(d.name.raw)].hash64
            name_index.append(
                FlatNameIndexEntry(
                    name_hash=nh,
                    module_id=d.module_id.raw,
                    name_sym=d.name.raw,
                    decl_id=d.decl_id.raw,
                    decl_kind=UInt32(d.kind.code),
                )
            )
        _sort_name_index(name_index)

        # 3. Signature/member tables.
        var param_records = List[FlatParamRecord](capacity=len(module.params))
        for i in range(len(module.params)):
            var p = module.params[i]
            param_records.append(
                FlatParamRecord(
                    name_sym=p.name.raw,
                    type_id=p.type_id.raw,
                    default_expr=p.default_expr.raw,
                    origin_raw=p.origin.raw,
                    flags=p.flags,
                    index=p.index,
                    constraint_start=p.constraint_start,
                    constraint_count=p.constraint_count,
                )
            )

        var arg_records = List[FlatArgRecord](capacity=len(module.args))
        for i in range(len(module.args)):
            var a = module.args[i]
            arg_records.append(
                FlatArgRecord(
                    name_sym=a.name.raw,
                    type_id=a.type_id.raw,
                    convention=a.convention.code,
                    flags=a.flags,
                    reserved=a.reserved,
                    origin_raw=a.origin.raw,
                    default_expr=a.default_expr.raw,
                    index=a.index,
                )
            )

        var field_records = List[FlatFieldRecord](capacity=len(module.fields))
        for i in range(len(module.fields)):
            var f = module.fields[i]
            field_records.append(
                FlatFieldRecord(
                    name_sym=f.name.raw,
                    type_id=f.type_id.raw,
                    default_expr=f.default_expr.raw,
                    origin_raw=f.origin.raw,
                    offset_index=f.offset_index,
                    flags=f.flags,
                )
            )

        var constraint_records = List[FlatConstraintRecord](
            capacity=len(module.constraints)
        )
        for i in range(len(module.constraints)):
            var c = module.constraints[i]
            constraint_records.append(
                FlatConstraintRecord(
                    kind=c.kind,
                    flags=c.flags,
                    reserved=c.reserved,
                    lhs_type=c.lhs_type.raw,
                    rhs_type=c.rhs_type.raw,
                    prop_expr=c.prop_expr.raw,
                    subject_decl=c.subject_decl.raw,
                    trait_decl=c.trait_decl.raw,
                )
            )

        var conf_records = List[FlatConformanceRecord](
            capacity=len(module.conformances)
        )
        var conf_index = List[FlatConformanceIndexEntry](
            capacity=len(module.conformances)
        )
        for i in range(len(module.conformances)):
            var cf = module.conformances[i]
            conf_records.append(
                FlatConformanceRecord(
                    subject_decl=cf.subject_decl.raw,
                    trait_decl=cf.trait_decl.raw,
                    subject_type=cf.subject_type.raw,
                    trait_type=cf.trait_type.raw,
                    kind=cf.kind,
                    flags=cf.flags,
                    reserved=cf.reserved,
                    constraint_start=cf.constraint_start,
                    constraint_count=cf.constraint_count,
                    reserved1=UInt32(0),
                )
            )
            conf_index.append(
                FlatConformanceIndexEntry(
                    key_hash=_conformance_key_hash(
                        cf.subject_decl.raw, cf.trait_decl.raw
                    ),
                    subject_decl=cf.subject_decl.raw,
                    trait_decl=cf.trait_decl.raw,
                    conformance_idx=UInt32(i),
                    kind=UInt32(cf.kind),
                )
            )
        _sort_conf_index(conf_index)

        # 4. Type store.
        var type_records = List[FlatTypeRecord](
            capacity=len(module.types.records)
        )
        for i in range(len(module.types.records)):
            var tr = module.types.records[i]
            type_records.append(
                FlatTypeRecord(
                    kind=tr.kind.code,
                    flags=tr.flags,
                    decl_id=tr.decl_id,
                    name_sym=tr.name_sym,
                    primary_type=tr.primary_type,
                    origin_raw=tr.origin.raw,
                    param_expr=tr.param_expr,
                    child_start=tr.child_start,
                    child_count=tr.child_count,
                    param_start=tr.param_start,
                    param_count=tr.param_count,
                    aux=tr.aux,
                    reserved=tr.reserved,
                )
            )

        var type_children = List[UInt32](capacity=len(module.types.children))
        for i in range(len(module.types.children)):
            type_children.append(module.types.children[i].raw)

        var type_param_args = List[UInt32](
            capacity=len(module.types.param_args)
        )
        for i in range(len(module.types.param_args)):
            type_param_args.append(module.types.param_args[i].raw)

        # 5. Origins (TIER_BASE only, via public OriginTable API).
        var base_origin_len = module.origins.base_len()
        var origin_records = List[FlatOriginRecord](capacity=base_origin_len)
        var origin_members = List[UInt32]()
        for i in range(base_origin_len):
            var oref = OriginRef.from_base(UInt32(i))
            if case .some(orec) = module.origins.get(oref):
                var mstart = UInt32(orec.member_start)
                var mcount = UInt32(orec.member_count)
                if orec.kind == OriginKind.UNION:
                    var mems = module.origins.get_members(oref)
                    mstart = UInt32(len(origin_members))
                    mcount = UInt32(len(mems))
                    for k in range(len(mems)):
                        origin_members.append(mems[k].raw)
                origin_records.append(
                    FlatOriginRecord(
                        kind=orec.kind.code,
                        mutability=orec.mutability.code,
                        flags=orec.flags,
                        decl_id=orec.decl_id,
                        sym_id=orec.sym_id,
                        parent_raw=orec.parent.raw,
                        member_start=mstart,
                        member_count=mcount,
                        depth=orec.depth,
                        reserved=orec.reserved,
                    )
                )

        # 6. Param expressions.
        var pe_records = List[FlatParamExprRecord](
            capacity=len(module.param_exprs.nodes)
        )
        for i in range(len(module.param_exprs.nodes)):
            var pn = module.param_exprs.nodes[i]
            pe_records.append(
                FlatParamExprRecord(
                    op=pn.op.code,
                    flags=pn.flags,
                    sym_id=pn.sym_id,
                    decl_id=pn.decl_id,
                    arg_start=pn.arg_start,
                    arg_count=pn.arg_count,
                    aux=pn.aux,
                    payload=pn.payload,
                )
            )

        var pe_args = List[UInt32](capacity=len(module.param_exprs.args))
        for i in range(len(module.param_exprs.args)):
            pe_args.append(module.param_exprs.args[i].raw)

        # 7. SSA / Region IR tables.
        var op_records = List[FlatOpRecord](capacity=len(module.ops))
        for i in range(len(module.ops)):
            var op = module.ops[i]
            op_records.append(
                FlatOpRecord(
                    kind=op.kind.code,
                    dialect=op.dialect.code,
                    flags=op.flags,
                    type_id=op.type_id.raw,
                    origin_raw=op.origin.raw,
                    callee_decl=op.callee_decl.raw,
                    name_sym=op.name_sym.raw,
                    param_expr=op.param_expr.raw,
                    operand_start=op.operand_start,
                    operand_count=op.operand_count,
                    result_start=op.result_start,
                    result_count=op.result_count,
                    region_start=op.region_start,
                    region_count=op.region_count,
                    span_start=op.span_start,
                    span_end=op.span_end,
                    reserved0=UInt32(0),
                    reserved1=UInt32(0),
                )
            )

        var reg_records = List[FlatRegionRecord](capacity=len(module.regions))
        for i in range(len(module.regions)):
            var r = module.regions[i]
            reg_records.append(
                FlatRegionRecord(
                    parent_op=r.parent_op.raw,
                    parent_decl=r.parent_decl.raw,
                    block_start=r.block_start,
                    block_count=r.block_count,
                )
            )

        var blk_records = List[FlatBlockRecord](capacity=len(module.blocks))
        for i in range(len(module.blocks)):
            var b = module.blocks[i]
            blk_records.append(
                FlatBlockRecord(
                    arg_start=b.arg_start,
                    arg_count=b.arg_count,
                    op_start=b.op_start,
                    op_count=b.op_count,
                )
            )

        var operands = List[UInt32](capacity=len(module.operands))
        for i in range(len(module.operands)):
            operands.append(module.operands[i].raw)

        var result_vals = List[UInt32](capacity=len(module.result_values))
        for i in range(len(module.result_values)):
            result_vals.append(module.result_values[i].raw)

        var val_types = List[UInt32](capacity=len(module.value_types))
        for i in range(len(module.value_types)):
            val_types.append(module.value_types[i].raw)

        var val_origins = List[UInt32](capacity=len(module.value_origins))
        for i in range(len(module.value_origins)):
            val_origins.append(module.value_origins[i].raw)

        var blk_args = List[UInt32](capacity=len(module.block_args))
        for i in range(len(module.block_args)):
            blk_args.append(module.block_args[i].raw)

        var blk_ops = List[UInt32](capacity=len(module.block_ops))
        for i in range(len(module.block_ops)):
            blk_ops.append(module.block_ops[i].raw)

        var reg_blocks = List[UInt32](capacity=len(module.region_blocks))
        for i in range(len(module.region_blocks)):
            reg_blocks.append(module.region_blocks[i].raw)

        var op_regs = List[UInt32](capacity=len(module.op_regions))
        for i in range(len(module.op_regions)):
            op_regs.append(module.op_regions[i].raw)

        # 7b. Module-level import/re-export records sorted by (module_id, export_name_sym, ...).
        var import_records = List[FlatImportRecord](
            capacity=len(module.imports)
        )
        for i in range(len(module.imports)):
            var im = module.imports[i]
            import_records.append(
                FlatImportRecord(
                    module_id=im.module_id.raw,
                    source_module_sym=im.source_module.raw,
                    source_name_sym=im.source_name.raw,
                    export_name_sym=im.export_name.raw,
                    relative_level=im.relative_level,
                    flags=im.flags,
                    reserved=im.reserved,
                )
            )
        _sort_imports(import_records)

        # 7c. Sparse declaration metadata (deprecated/replacement/since_version), sorted by decl_id.
        var decl_meta_records = List[FlatDeclMetaRecord](
            capacity=len(module.decl_metas)
        )
        for i in range(len(module.decl_metas)):
            var dm = module.decl_metas[i]
            decl_meta_records.append(
                FlatDeclMetaRecord(
                    decl_id=dm.decl_id.raw,
                    deprecated_sym=dm.deprecated_sym.raw,
                    replacement_sym=dm.replacement_sym.raw,
                    since_version_sym=dm.since_version_sym.raw,
                )
            )
        _sort_decl_metas(decl_meta_records)

        # 8. Lay out 64B-aligned sections right after the directory.
        var dir_end = (
            FLAT_HEADER_SIZE + BASE_IMAGE_SECTION_COUNT * FLAT_SECTION_DESC_SIZE
        )
        var cursor = align_up_64(dir_end)
        var descs = List[FlatSectionDesc](capacity=BASE_IMAGE_SECTION_COUNT)

        def push_sec(
            mut descs_out: List[FlatSectionDesc],
            mut cur: Int,
            kind: UInt32,
            elem_sz: Int,
            count: Int,
        ):
            var off = align_up_64(cur)
            var blen = count * elem_sz
            descs_out.append(
                FlatSectionDesc(
                    kind=kind,
                    elem_size=UInt32(elem_sz),
                    offset=UInt64(off),
                    byte_len=UInt64(blen),
                    count=UInt64(count),
                )
            )
            cur = align_up_64(off + blen)

        push_sec(descs, cursor, SEC_STRINGS, 1, len(str_bytes))
        push_sec(
            descs,
            cursor,
            SEC_STRING_ENTRIES,
            size_of[FlatStringEntry](),
            len(str_entries),
        )
        push_sec(
            descs,
            cursor,
            SEC_MODULES,
            size_of[FlatModuleRecord](),
            len(mod_records),
        )
        push_sec(
            descs,
            cursor,
            SEC_DECLS,
            size_of[FlatDeclRecord](),
            len(decl_records),
        )
        push_sec(
            descs,
            cursor,
            SEC_PARAMS,
            size_of[FlatParamRecord](),
            len(param_records),
        )
        push_sec(
            descs, cursor, SEC_ARGS, size_of[FlatArgRecord](), len(arg_records)
        )
        push_sec(
            descs,
            cursor,
            SEC_FIELDS,
            size_of[FlatFieldRecord](),
            len(field_records),
        )
        push_sec(
            descs,
            cursor,
            SEC_CONSTRAINTS,
            size_of[FlatConstraintRecord](),
            len(constraint_records),
        )
        push_sec(
            descs,
            cursor,
            SEC_CONFORMANCES,
            size_of[FlatConformanceRecord](),
            len(conf_records),
        )
        push_sec(
            descs,
            cursor,
            SEC_TYPES,
            size_of[FlatTypeRecord](),
            len(type_records),
        )
        push_sec(descs, cursor, SEC_TYPE_CHILDREN, 4, len(type_children))
        push_sec(descs, cursor, SEC_TYPE_PARAM_ARGS, 4, len(type_param_args))
        push_sec(
            descs,
            cursor,
            SEC_ORIGINS,
            size_of[FlatOriginRecord](),
            len(origin_records),
        )
        push_sec(descs, cursor, SEC_ORIGIN_MEMBERS, 4, len(origin_members))
        push_sec(
            descs,
            cursor,
            SEC_PARAM_EXPRS,
            size_of[FlatParamExprRecord](),
            len(pe_records),
        )
        push_sec(descs, cursor, SEC_PARAM_EXPR_ARGS, 4, len(pe_args))
        push_sec(
            descs, cursor, SEC_OPS, size_of[FlatOpRecord](), len(op_records)
        )
        push_sec(
            descs,
            cursor,
            SEC_NAME_INDEX,
            size_of[FlatNameIndexEntry](),
            len(name_index),
        )
        push_sec(
            descs,
            cursor,
            SEC_CONFORMANCE_INDEX,
            size_of[FlatConformanceIndexEntry](),
            len(conf_index),
        )
        push_sec(
            descs,
            cursor,
            SEC_REGIONS,
            size_of[FlatRegionRecord](),
            len(reg_records),
        )
        push_sec(
            descs,
            cursor,
            SEC_BLOCKS,
            size_of[FlatBlockRecord](),
            len(blk_records),
        )
        push_sec(descs, cursor, SEC_OPERANDS, 4, len(operands))
        push_sec(descs, cursor, SEC_RESULT_VALUES, 4, len(result_vals))
        push_sec(descs, cursor, SEC_VALUE_TYPES, 4, len(val_types))
        push_sec(descs, cursor, SEC_VALUE_ORIGINS, 4, len(val_origins))
        push_sec(descs, cursor, SEC_BLOCK_ARGS, 4, len(blk_args))
        push_sec(descs, cursor, SEC_BLOCK_OPS, 4, len(blk_ops))
        push_sec(descs, cursor, SEC_REGION_BLOCKS, 4, len(reg_blocks))
        push_sec(descs, cursor, SEC_OP_REGIONS, 4, len(op_regs))
        push_sec(
            descs,
            cursor,
            SEC_IMPORTS,
            size_of[FlatImportRecord](),
            len(import_records),
        )
        push_sec(
            descs,
            cursor,
            SEC_DECL_META,
            size_of[FlatDeclMetaRecord](),
            len(decl_meta_records),
        )

        var total_bytes = align_up_64(cursor)
        var buf = List[UInt8](length=total_bytes, fill=UInt8(0))
        var base_addr = Int(buf.unsafe_ptr())

        # 9. Emit section directory & all payloads.
        _write_pod_list(base_addr, FLAT_HEADER_SIZE, descs)
        _write_u8_slice(base_addr, Int(descs[0].offset), str_bytes)
        _write_pod_list(base_addr, Int(descs[1].offset), str_entries)
        _write_pod_list(base_addr, Int(descs[2].offset), mod_records)
        _write_pod_list(base_addr, Int(descs[3].offset), decl_records)
        _write_pod_list(base_addr, Int(descs[4].offset), param_records)
        _write_pod_list(base_addr, Int(descs[5].offset), arg_records)
        _write_pod_list(base_addr, Int(descs[6].offset), field_records)
        _write_pod_list(base_addr, Int(descs[7].offset), constraint_records)
        _write_pod_list(base_addr, Int(descs[8].offset), conf_records)
        _write_pod_list(base_addr, Int(descs[9].offset), type_records)
        _write_pod_list(base_addr, Int(descs[10].offset), type_children)
        _write_pod_list(base_addr, Int(descs[11].offset), type_param_args)
        _write_pod_list(base_addr, Int(descs[12].offset), origin_records)
        _write_pod_list(base_addr, Int(descs[13].offset), origin_members)
        _write_pod_list(base_addr, Int(descs[14].offset), pe_records)
        _write_pod_list(base_addr, Int(descs[15].offset), pe_args)
        _write_pod_list(base_addr, Int(descs[16].offset), op_records)
        _write_pod_list(base_addr, Int(descs[17].offset), name_index)
        _write_pod_list(base_addr, Int(descs[18].offset), conf_index)
        _write_pod_list(base_addr, Int(descs[19].offset), reg_records)
        _write_pod_list(base_addr, Int(descs[20].offset), blk_records)
        _write_pod_list(base_addr, Int(descs[21].offset), operands)
        _write_pod_list(base_addr, Int(descs[22].offset), result_vals)
        _write_pod_list(base_addr, Int(descs[23].offset), val_types)
        _write_pod_list(base_addr, Int(descs[24].offset), val_origins)
        _write_pod_list(base_addr, Int(descs[25].offset), blk_args)
        _write_pod_list(base_addr, Int(descs[26].offset), blk_ops)
        _write_pod_list(base_addr, Int(descs[27].offset), reg_blocks)
        _write_pod_list(base_addr, Int(descs[28].offset), op_regs)
        _write_pod_list(base_addr, Int(descs[29].offset), import_records)
        _write_pod_list(base_addr, Int(descs[30].offset), decl_meta_records)

        # 10. Write header and compute 4-lane stripe checksum.
        var hdr = BaseImageHeader()
        hdr.magic = FLAT_MAGIC
        hdr.format_version = FLAT_FORMAT_VERSION
        hdr.flags = FLAT_FLAG_LITTLE_ENDIAN
        hdr.toolchain_hash = toolchain_hash
        hdr.source_checksum = source_checksum
        hdr.payload_checksum = UInt64(0)
        hdr.total_bytes = UInt64(total_bytes)
        hdr.section_count = UInt32(BASE_IMAGE_SECTION_COUNT)
        hdr.header_size = UInt32(FLAT_HEADER_SIZE)
        hdr.section_dir_offset = UInt64(FLAT_HEADER_SIZE)
        hdr.section_dir_entry_size = UInt32(FLAT_SECTION_DESC_SIZE)
        hdr.alignment = UInt32(FLAT_ALIGN)
        hdr.module_count = UInt32(len(mod_records))
        hdr.decl_count = UInt32(len(decl_records))
        hdr.type_count = UInt32(len(type_records))
        hdr.origin_count = UInt32(len(origin_records))
        hdr.param_expr_count = UInt32(len(pe_records))
        hdr.op_count = UInt32(len(op_records))
        hdr.string_count = UInt32(len(str_entries))
        hdr.name_index_count = UInt32(len(name_index))
        hdr.conformance_index_count = UInt32(len(conf_index))

        var hdr_ptr = MutPointer[BaseImageHeader, MutUnsafeUntrackedOrigin](
            unsafe_from_address=base_addr
        )
        hdr_ptr[] = hdr
        var byte_ptr = ImmPointer[UInt8, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=base_addr
        )
        hdr.payload_checksum = compute_flat_image_checksum(
            byte_ptr, total_bytes
        )
        hdr_ptr[] = hdr
        return buf^

    @staticmethod
    def write_atomic(
        module: CoreModule,
        target_path: String,
        toolchain_hash: UInt64 = UInt64(0),
        source_checksum: UInt64 = UInt64(0),
    ) raises BaseImageError -> Int:
        """Build `module` into a flat image and write atomically to `target_path`.
        """
        var bytes = BaseImageBuilder.build_bytes(
            module,
            toolchain_hash=toolchain_hash,
            source_checksum=source_checksum,
        )
        try:
            atomic_write_file(target_path, Span(bytes))
        except err:
            raise BaseImageError.from_mmap(err)
        return len(bytes)

    @staticmethod
    def write_to_cache(
        module: CoreModule,
        toolchain_ver: String,
        source_sha: UInt64,
        toolchain_hash: UInt64 = UInt64(0),
        cache_dir: String = "",
    ) raises BaseImageError -> String:
        """Build and atomically store image at `<cache_dir>/base_<ver>_<sha>.moimg`.
        """
        var dir = (
            cache_dir if cache_dir.byte_length() > 0 else default_cache_dir()
        )
        try:
            ensure_dir_all(dir)
        except err:
            raise BaseImageError.from_mmap(err)
        var path = base_image_cache_path(toolchain_ver, source_sha, dir)
        _ = BaseImageBuilder.write_atomic(
            module,
            path,
            toolchain_hash=toolchain_hash,
            source_checksum=source_sha,
        )
        return path^


# ===-----------------------------------------------------------------------===#
# FrozenBaseImage (zero-copy mmap wrapped in FrozenArc)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _SecSlice(Defaultable, TrivialRegisterPassable):
    var offset: Int
    var count: Int

    def __init__(out self):
        self.offset = 0
        self.count = 0


struct _BaseImageState(Movable):
    """Unique owner of a validated memory-mapped `MOV4BASE` v1 image."""

    var region: MmapRegion
    var header: BaseImageHeader
    var strings: _SecSlice
    var string_entries: _SecSlice
    var modules: _SecSlice
    var decls: _SecSlice
    var params: _SecSlice
    var args: _SecSlice
    var fields: _SecSlice
    var constraints: _SecSlice
    var conformances: _SecSlice
    var types: _SecSlice
    var type_children: _SecSlice
    var type_param_args: _SecSlice
    var origins: _SecSlice
    var origin_members: _SecSlice
    var param_exprs: _SecSlice
    var param_expr_args: _SecSlice
    var ops: _SecSlice
    var name_index: _SecSlice
    var conformance_index: _SecSlice
    var regions: _SecSlice
    var blocks: _SecSlice
    var operands: _SecSlice
    var result_values: _SecSlice
    var value_types: _SecSlice
    var value_origins: _SecSlice
    var block_args: _SecSlice
    var block_ops: _SecSlice
    var region_blocks: _SecSlice
    var op_regions: _SecSlice
    var imports: _SecSlice
    var decl_metas: _SecSlice

    def __init__(out self, var region: MmapRegion, header: BaseImageHeader):
        self.region = region^
        self.header = header
        self.strings = _SecSlice()
        self.string_entries = _SecSlice()
        self.modules = _SecSlice()
        self.decls = _SecSlice()
        self.params = _SecSlice()
        self.args = _SecSlice()
        self.fields = _SecSlice()
        self.constraints = _SecSlice()
        self.conformances = _SecSlice()
        self.types = _SecSlice()
        self.type_children = _SecSlice()
        self.type_param_args = _SecSlice()
        self.origins = _SecSlice()
        self.origin_members = _SecSlice()
        self.param_exprs = _SecSlice()
        self.param_expr_args = _SecSlice()
        self.ops = _SecSlice()
        self.name_index = _SecSlice()
        self.conformance_index = _SecSlice()
        self.regions = _SecSlice()
        self.blocks = _SecSlice()
        self.operands = _SecSlice()
        self.result_values = _SecSlice()
        self.value_types = _SecSlice()
        self.value_origins = _SecSlice()
        self.block_args = _SecSlice()
        self.block_ops = _SecSlice()
        self.region_blocks = _SecSlice()
        self.op_regions = _SecSlice()
        self.imports = _SecSlice()
        self.decl_metas = _SecSlice()

    def __init__(out self, *, deinit move: Self):
        self.region = move.region^
        self.header = move.header
        self.strings = move.strings
        self.string_entries = move.string_entries
        self.modules = move.modules
        self.decls = move.decls
        self.params = move.params
        self.args = move.args
        self.fields = move.fields
        self.constraints = move.constraints
        self.conformances = move.conformances
        self.types = move.types
        self.type_children = move.type_children
        self.type_param_args = move.type_param_args
        self.origins = move.origins
        self.origin_members = move.origin_members
        self.param_exprs = move.param_exprs
        self.param_expr_args = move.param_expr_args
        self.ops = move.ops
        self.name_index = move.name_index
        self.conformance_index = move.conformance_index
        self.regions = move.regions
        self.blocks = move.blocks
        self.operands = move.operands
        self.result_values = move.result_values
        self.value_types = move.value_types
        self.value_origins = move.value_origins
        self.block_args = move.block_args
        self.block_ops = move.block_ops
        self.region_blocks = move.region_blocks
        self.op_regions = move.op_regions
        self.imports = move.imports
        self.decl_metas = move.decl_metas

    def record_section(mut self, desc: FlatSectionDesc):
        var sl = _SecSlice(Int(desc.offset), Int(desc.count))
        var k = desc.kind
        if k == SEC_STRINGS:
            self.strings = sl
        elif k == SEC_STRING_ENTRIES:
            self.string_entries = sl
        elif k == SEC_MODULES:
            self.modules = sl
        elif k == SEC_DECLS:
            self.decls = sl
        elif k == SEC_PARAMS:
            self.params = sl
        elif k == SEC_ARGS:
            self.args = sl
        elif k == SEC_FIELDS:
            self.fields = sl
        elif k == SEC_CONSTRAINTS:
            self.constraints = sl
        elif k == SEC_CONFORMANCES:
            self.conformances = sl
        elif k == SEC_TYPES:
            self.types = sl
        elif k == SEC_TYPE_CHILDREN:
            self.type_children = sl
        elif k == SEC_TYPE_PARAM_ARGS:
            self.type_param_args = sl
        elif k == SEC_ORIGINS:
            self.origins = sl
        elif k == SEC_ORIGIN_MEMBERS:
            self.origin_members = sl
        elif k == SEC_PARAM_EXPRS:
            self.param_exprs = sl
        elif k == SEC_PARAM_EXPR_ARGS:
            self.param_expr_args = sl
        elif k == SEC_OPS:
            self.ops = sl
        elif k == SEC_NAME_INDEX:
            self.name_index = sl
        elif k == SEC_CONFORMANCE_INDEX:
            self.conformance_index = sl
        elif k == SEC_REGIONS:
            self.regions = sl
        elif k == SEC_BLOCKS:
            self.blocks = sl
        elif k == SEC_OPERANDS:
            self.operands = sl
        elif k == SEC_RESULT_VALUES:
            self.result_values = sl
        elif k == SEC_VALUE_TYPES:
            self.value_types = sl
        elif k == SEC_VALUE_ORIGINS:
            self.value_origins = sl
        elif k == SEC_BLOCK_ARGS:
            self.block_args = sl
        elif k == SEC_BLOCK_OPS:
            self.block_ops = sl
        elif k == SEC_REGION_BLOCKS:
            self.region_blocks = sl
        elif k == SEC_OP_REGIONS:
            self.op_regions = sl
        elif k == SEC_IMPORTS:
            self.imports = sl
        elif k == SEC_DECL_META:
            self.decl_metas = sl


struct FrozenBaseImage(ImplicitlyCopyable, Movable, RegisterPassable):
    """Thread-safe zero-copy reader over a mapped `MOV4BASE` v1 base image.

    Wrapped in `FrozenArc[_BaseImageState]` so clones are O(1) atomic refcount
    bumps with zero copies, zero retained FDs, and `HIGH` durability.
    """

    var _arc: FrozenArc[_BaseImageState]

    def __init__(out self, var state: _BaseImageState):
        self._arc = FrozenArc(state^)

    @staticmethod
    def open(
        path: String,
        verify_checksum: Bool = False,
        advise_random: Bool = False,
    ) raises BaseImageError -> FrozenBaseImage:
        """Memory-map `path` read-only and eagerly validate header and directory.

        Defaults to `verify_checksum=False` so warm opens stay well under 1 ms
        (and avoid faulting all pages up front on cold disks). When both
        `verify_checksum=True` and `advise_random=True`, `MADV_SEQUENTIAL` is
        applied for the checksum scan and `MADV_RANDOM` only afterward.
        """
        var region: MmapRegion
        try:
            region = MmapRegion.open_readonly(path, min_size=FLAT_HEADER_SIZE)
        except err:
            raise BaseImageError.from_mmap(err)

        if verify_checksum:
            _ = region.advise(MADV_SEQUENTIAL)

        var base = region.base_addr()
        var file_len = region.length()
        var byte_ptr = ImmPointer[UInt8, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=base
        )

        var hdr: BaseImageHeader
        try:
            hdr = validate_flat_image(
                byte_ptr, file_len, verify_checksum=verify_checksum
            )
        except err:
            raise BaseImageError.from_validation(err)

        if advise_random:
            _ = region.advise(MADV_RANDOM)

        var state = _BaseImageState(region^, hdr)
        var dir_ptr = ImmPointer[FlatSectionDesc, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=base + Int(hdr.section_dir_offset)
        )
        for i in range(Int(hdr.section_count)):
            state.record_section(dir_ptr[unsafe_offset=i])

        return FrozenBaseImage(state^)

    # -- Metadata & advisory helpers --

    @always_inline
    def base_addr(self) -> Int:
        return self._arc.get().region.base_addr()

    @always_inline
    def file_size(self) -> Int:
        return self._arc.get().region.length()

    @always_inline
    def is_open(self) -> Bool:
        return self._arc.get().region.is_open()

    @always_inline
    def strong_count(self) -> UInt64:
        return self._arc.strong_count()

    @always_inline
    def durability(self) -> UInt8:
        return BASE_IMAGE_DURABILITY_HIGH

    @always_inline
    def header(self) -> BaseImageHeader:
        return self._arc.get().header

    def advise_random(self) -> c_int:
        return self._arc.get().region.advise(MADV_RANDOM)

    def advise_sequential(self) -> c_int:
        return self._arc.get().region.advise(MADV_SEQUENTIAL)

    def advise_willneed(self) -> c_int:
        return self._arc.get().region.advise(MADV_WILLNEED)

    def verify_checksum(self) -> Bool:
        """Compute and verify the full-image 4-lane stripe checksum."""
        if not self.is_open():
            return False
        var ptr = ImmPointer[UInt8, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=self.base_addr()
        )
        return (
            compute_flat_image_checksum(ptr, self.file_size())
            == self.header().payload_checksum
        )

    # -- Counts --

    @always_inline
    def module_count(self) -> Int:
        return self._arc.get().modules.count

    @always_inline
    def decl_count(self) -> Int:
        return self._arc.get().decls.count

    @always_inline
    def param_count(self) -> Int:
        return self._arc.get().params.count

    @always_inline
    def arg_count(self) -> Int:
        return self._arc.get().args.count

    @always_inline
    def field_count(self) -> Int:
        return self._arc.get().fields.count

    @always_inline
    def constraint_count(self) -> Int:
        return self._arc.get().constraints.count

    @always_inline
    def conformance_count(self) -> Int:
        return self._arc.get().conformances.count

    @always_inline
    def type_count(self) -> Int:
        return self._arc.get().types.count

    @always_inline
    def origin_count(self) -> Int:
        return self._arc.get().origins.count

    @always_inline
    def param_expr_count(self) -> Int:
        return self._arc.get().param_exprs.count

    @always_inline
    def op_count(self) -> Int:
        return self._arc.get().ops.count

    @always_inline
    def region_count(self) -> Int:
        return self._arc.get().regions.count

    @always_inline
    def block_count(self) -> Int:
        return self._arc.get().blocks.count

    @always_inline
    def value_count(self) -> Int:
        return self._arc.get().value_types.count

    @always_inline
    def string_count(self) -> Int:
        return self._arc.get().string_entries.count

    @always_inline
    def name_index_count(self) -> Int:
        return self._arc.get().name_index.count

    @always_inline
    def conformance_index_count(self) -> Int:
        return self._arc.get().conformance_index.count

    @always_inline
    def import_count(self) -> Int:
        return self._arc.get().imports.count

    @always_inline
    def decl_meta_count(self) -> Int:
        return self._arc.get().decl_metas.count

    # -- Zero-copy section spans tied to ImmOrigin(o) --

    @always_inline
    def _span[
        o: Origin, //, T: AnyType
    ](ref[o] self, sl: _SecSlice) -> Span[T, ImmOrigin(o)]:
        if sl.count == 0:
            return Span[T, ImmOrigin(o)]()
        var ptr = ImmPointer[T, ImmOrigin(o)](
            unsafe_from_address=self._arc.get().region.base_addr() + sl.offset
        )
        return Span[T, ImmOrigin(o)](unsafe_ptr=ptr, length=sl.count)

    def string_bytes[o: Origin, //](ref[o] self) -> Span[UInt8, ImmOrigin(o)]:
        return self._span[UInt8](self._arc.get().strings)

    def string_entries[
        o: Origin, //
    ](ref[o] self) -> Span[FlatStringEntry, ImmOrigin(o)]:
        return self._span[FlatStringEntry](self._arc.get().string_entries)

    def modules[
        o: Origin, //
    ](ref[o] self) -> Span[FlatModuleRecord, ImmOrigin(o)]:
        return self._span[FlatModuleRecord](self._arc.get().modules)

    def decls[o: Origin, //](ref[o] self) -> Span[FlatDeclRecord, ImmOrigin(o)]:
        return self._span[FlatDeclRecord](self._arc.get().decls)

    def params[
        o: Origin, //
    ](ref[o] self) -> Span[FlatParamRecord, ImmOrigin(o)]:
        return self._span[FlatParamRecord](self._arc.get().params)

    def args[o: Origin, //](ref[o] self) -> Span[FlatArgRecord, ImmOrigin(o)]:
        return self._span[FlatArgRecord](self._arc.get().args)

    def fields[
        o: Origin, //
    ](ref[o] self) -> Span[FlatFieldRecord, ImmOrigin(o)]:
        return self._span[FlatFieldRecord](self._arc.get().fields)

    def constraints[
        o: Origin, //
    ](ref[o] self) -> Span[FlatConstraintRecord, ImmOrigin(o)]:
        return self._span[FlatConstraintRecord](self._arc.get().constraints)

    def conformances[
        o: Origin, //
    ](ref[o] self) -> Span[FlatConformanceRecord, ImmOrigin(o)]:
        return self._span[FlatConformanceRecord](self._arc.get().conformances)

    def types[o: Origin, //](ref[o] self) -> Span[FlatTypeRecord, ImmOrigin(o)]:
        return self._span[FlatTypeRecord](self._arc.get().types)

    def type_children[o: Origin, //](ref[o] self) -> Span[UInt32, ImmOrigin(o)]:
        return self._span[UInt32](self._arc.get().type_children)

    def type_param_args[
        o: Origin, //
    ](ref[o] self) -> Span[UInt32, ImmOrigin(o)]:
        return self._span[UInt32](self._arc.get().type_param_args)

    def origins[
        o: Origin, //
    ](ref[o] self) -> Span[FlatOriginRecord, ImmOrigin(o)]:
        return self._span[FlatOriginRecord](self._arc.get().origins)

    def origin_members[
        o: Origin, //
    ](ref[o] self) -> Span[UInt32, ImmOrigin(o)]:
        return self._span[UInt32](self._arc.get().origin_members)

    def param_exprs[
        o: Origin, //
    ](ref[o] self) -> Span[FlatParamExprRecord, ImmOrigin(o)]:
        return self._span[FlatParamExprRecord](self._arc.get().param_exprs)

    def param_expr_args[
        o: Origin, //
    ](ref[o] self) -> Span[UInt32, ImmOrigin(o)]:
        return self._span[UInt32](self._arc.get().param_expr_args)

    def ops[o: Origin, //](ref[o] self) -> Span[FlatOpRecord, ImmOrigin(o)]:
        return self._span[FlatOpRecord](self._arc.get().ops)

    def name_index[
        o: Origin, //
    ](ref[o] self) -> Span[FlatNameIndexEntry, ImmOrigin(o)]:
        return self._span[FlatNameIndexEntry](self._arc.get().name_index)

    def conformance_index[
        o: Origin, //
    ](ref[o] self) -> Span[FlatConformanceIndexEntry, ImmOrigin(o)]:
        return self._span[FlatConformanceIndexEntry](
            self._arc.get().conformance_index
        )

    def regions[
        o: Origin, //
    ](ref[o] self) -> Span[FlatRegionRecord, ImmOrigin(o)]:
        return self._span[FlatRegionRecord](self._arc.get().regions)

    def blocks[
        o: Origin, //
    ](ref[o] self) -> Span[FlatBlockRecord, ImmOrigin(o)]:
        return self._span[FlatBlockRecord](self._arc.get().blocks)

    def operands[o: Origin, //](ref[o] self) -> Span[UInt32, ImmOrigin(o)]:
        return self._span[UInt32](self._arc.get().operands)

    def result_values[o: Origin, //](ref[o] self) -> Span[UInt32, ImmOrigin(o)]:
        return self._span[UInt32](self._arc.get().result_values)

    def value_types[o: Origin, //](ref[o] self) -> Span[UInt32, ImmOrigin(o)]:
        return self._span[UInt32](self._arc.get().value_types)

    def value_origins[o: Origin, //](ref[o] self) -> Span[UInt32, ImmOrigin(o)]:
        return self._span[UInt32](self._arc.get().value_origins)

    def block_args[o: Origin, //](ref[o] self) -> Span[UInt32, ImmOrigin(o)]:
        return self._span[UInt32](self._arc.get().block_args)

    def block_ops[o: Origin, //](ref[o] self) -> Span[UInt32, ImmOrigin(o)]:
        return self._span[UInt32](self._arc.get().block_ops)

    def region_blocks[o: Origin, //](ref[o] self) -> Span[UInt32, ImmOrigin(o)]:
        return self._span[UInt32](self._arc.get().region_blocks)

    def op_regions[o: Origin, //](ref[o] self) -> Span[UInt32, ImmOrigin(o)]:
        return self._span[UInt32](self._arc.get().op_regions)

    def imports[
        o: Origin, //
    ](ref[o] self) -> Span[FlatImportRecord, ImmOrigin(o)]:
        return self._span[FlatImportRecord](self._arc.get().imports)

    def decl_metas[
        o: Origin, //
    ](ref[o] self) -> Span[FlatDeclMetaRecord, ImmOrigin(o)]:
        return self._span[FlatDeclMetaRecord](self._arc.get().decl_metas)

    # -- Zero-copy string & record lookups --

    def get_str_opt[
        o: Origin, //
    ](ref[o] self, sym_raw: UInt32) -> Optional[StringSpan[ImmOrigin(o)]]:
        """Return zero-copy UTF-8 `StringSpan` for `sym_raw`, or `None` if invalid/OOB.
        """
        if sym_raw == INVALID_RAW_ID:
            return None
        var entries = self.string_entries()
        var idx = Int(sym_raw)
        if idx < 0 or idx >= len(entries):
            return None
        var ent = entries[idx]
        var bytes = self.string_bytes()
        var off = Int(ent.offset)
        var n = Int(ent.byte_len)
        if off < 0 or n < 0 or off > len(bytes) or n > (len(bytes) - off):
            return None
        if n == 0:
            return Optional(
                StringSpan(unsafe_from_utf8=Span[UInt8, ImmOrigin(o)]())
            )
        var ptr = ImmPointer[UInt8, ImmOrigin(o)](
            unsafe_from_address=Int(bytes.unsafe_ptr()) + off
        )
        return Optional(
            StringSpan(
                unsafe_from_utf8=Span[UInt8, ImmOrigin(o)](
                    unsafe_ptr=ptr, length=n
                )
            )
        )

    def get_str[
        o: Origin, //
    ](ref[o] self, sym_raw: UInt32) -> StringSpan[ImmOrigin(o)]:
        """Return zero-copy UTF-8 `StringSpan` for `sym_raw` (empty if invalid/OOB).
        """
        if case .some(s) = self.get_str_opt(sym_raw):
            return s
        return StringSpan(unsafe_from_utf8=Span[UInt8, ImmOrigin(o)]())

    def get_str[
        o: Origin, //
    ](ref[o] self, sym: SymId) -> StringSpan[ImmOrigin(o)]:
        return self.get_str(sym.raw)

    def module_record(self, module_id: UInt32) -> Optional[FlatModuleRecord]:
        if module_id == INVALID_RAW_ID:
            return None
        var mods = self.modules()
        var idx = Int(module_id)
        if idx < 0 or idx >= len(mods):
            return None
        return Optional(mods[idx])

    def decl_record(self, decl_id: UInt32) -> Optional[FlatDeclRecord]:
        if decl_id == INVALID_RAW_ID:
            return None
        var ds = self.decls()
        var idx = Int(decl_id)
        if idx < 0 or idx >= len(ds):
            return None
        return Optional(ds[idx])

    def type_record(self, type_id: UInt32) -> Optional[FlatTypeRecord]:
        if type_id == INVALID_RAW_ID:
            return None
        var ts = self.types()
        var idx = Int(type_id)
        if idx < 0 or idx >= len(ts):
            return None
        return Optional(ts[idx])

    def origin_record(
        self, origin_ref: OriginRef
    ) -> Optional[FlatOriginRecord]:
        if not origin_ref.is_base():
            return None
        var os = self.origins()
        var idx = Int(origin_ref.index())
        if idx < 0 or idx >= len(os):
            return None
        return Optional(os[idx])

    def param_expr_record(
        self, expr_id: UInt32
    ) -> Optional[FlatParamExprRecord]:
        if expr_id == INVALID_RAW_ID:
            return None
        var ps = self.param_exprs()
        var idx = Int(expr_id)
        if idx < 0 or idx >= len(ps):
            return None
        return Optional(ps[idx])

    def op_record(self, op_id: UInt32) -> Optional[FlatOpRecord]:
        if op_id == INVALID_RAW_ID:
            return None
        var ops_s = self.ops()
        var idx = Int(op_id)
        if idx < 0 or idx >= len(ops_s):
            return None
        return Optional(ops_s[idx])

    def region_record(self, region_id: UInt32) -> Optional[FlatRegionRecord]:
        if region_id == INVALID_RAW_ID:
            return None
        var rs = self.regions()
        var idx = Int(region_id)
        if idx < 0 or idx >= len(rs):
            return None
        return Optional(rs[idx])

    def block_record(self, block_id: UInt32) -> Optional[FlatBlockRecord]:
        if block_id == INVALID_RAW_ID:
            return None
        var bs = self.blocks()
        var idx = Int(block_id)
        if idx < 0 or idx >= len(bs):
            return None
        return Optional(bs[idx])

    def conformance_record(
        self, conf_idx: UInt32
    ) -> Optional[FlatConformanceRecord]:
        if conf_idx == INVALID_RAW_ID:
            return None
        var cfs = self.conformances()
        var idx = Int(conf_idx)
        if idx < 0 or idx >= len(cfs):
            return None
        return Optional(cfs[idx])

    # -- Bounds-checked zero-copy sub-slices --

    @always_inline
    def _subslice[
        o: Origin, //, T: AnyType
    ](
        ref[o] self, full: Span[T, ImmOrigin(o)], start: UInt32, count: UInt32
    ) -> Span[T, ImmOrigin(o)]:
        var s = Int(start)
        var n = Int(count)
        if n <= 0 or s < 0 or s > len(full) or n > (len(full) - s):
            return Span[T, ImmOrigin(o)]()
        var ptr = ImmPointer[T, ImmOrigin(o)](
            unsafe_from_address=Int(full.unsafe_ptr()) + s * size_of[T]()
        )
        return Span[T, ImmOrigin(o)](unsafe_ptr=ptr, length=n)

    def decl_params[
        o: Origin, //
    ](ref[o] self, decl_id: UInt32) -> Span[FlatParamRecord, ImmOrigin(o)]:
        if case .some(d) = self.decl_record(decl_id):
            return self._subslice(self.params(), d.param_start, d.param_count)
        return Span[FlatParamRecord, ImmOrigin(o)]()

    def decl_args[
        o: Origin, //
    ](ref[o] self, decl_id: UInt32) -> Span[FlatArgRecord, ImmOrigin(o)]:
        if case .some(d) = self.decl_record(decl_id):
            return self._subslice(self.args(), d.arg_start, d.arg_count)
        return Span[FlatArgRecord, ImmOrigin(o)]()

    def decl_fields[
        o: Origin, //
    ](ref[o] self, decl_id: UInt32) -> Span[FlatFieldRecord, ImmOrigin(o)]:
        if case .some(d) = self.decl_record(decl_id):
            return self._subslice(self.fields(), d.field_start, d.field_count)
        return Span[FlatFieldRecord, ImmOrigin(o)]()

    def decl_constraints[
        o: Origin, //
    ](ref[o] self, decl_id: UInt32) -> Span[FlatConstraintRecord, ImmOrigin(o)]:
        if case .some(d) = self.decl_record(decl_id):
            return self._subslice(
                self.constraints(), d.constraint_start, d.constraint_count
            )
        return Span[FlatConstraintRecord, ImmOrigin(o)]()

    def decl_conformances[
        o: Origin, //
    ](ref[o] self, decl_id: UInt32) -> Span[
        FlatConformanceRecord, ImmOrigin(o)
    ]:
        if case .some(d) = self.decl_record(decl_id):
            return self._subslice(
                self.conformances(), d.conformance_start, d.conformance_count
            )
        return Span[FlatConformanceRecord, ImmOrigin(o)]()

    def param_constraints[
        o: Origin, //
    ](ref[o] self, param: FlatParamRecord) -> Span[
        FlatConstraintRecord, ImmOrigin(o)
    ]:
        return self._subslice(
            self.constraints(), param.constraint_start, param.constraint_count
        )

    def conformance_constraints[
        o: Origin, //
    ](ref[o] self, conf: FlatConformanceRecord) -> Span[
        FlatConstraintRecord, ImmOrigin(o)
    ]:
        return self._subslice(
            self.constraints(), conf.constraint_start, conf.constraint_count
        )

    def type_children_slice[
        o: Origin, //
    ](ref[o] self, ty: FlatTypeRecord) -> Span[UInt32, ImmOrigin(o)]:
        return self._subslice(
            self.type_children(), ty.child_start, ty.child_count
        )

    def type_param_args_slice[
        o: Origin, //
    ](ref[o] self, ty: FlatTypeRecord) -> Span[UInt32, ImmOrigin(o)]:
        return self._subslice(
            self.type_param_args(), ty.param_start, ty.param_count
        )

    def origin_members_slice[
        o: Origin, //
    ](ref[o] self, orig: FlatOriginRecord) -> Span[UInt32, ImmOrigin(o)]:
        return self._subslice(
            self.origin_members(), orig.member_start, orig.member_count
        )

    def param_expr_args_slice[
        o: Origin, //
    ](ref[o] self, expr: FlatParamExprRecord) -> Span[UInt32, ImmOrigin(o)]:
        return self._subslice(
            self.param_expr_args(), expr.arg_start, expr.arg_count
        )

    # -- O(log N) binary-search index lookups --

    def _lower_bound_name_hash(self, name_hash: UInt64) -> Int:
        var idx = self.name_index()
        var lo = 0
        var hi = len(idx)
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            if idx[mid].name_hash < name_hash:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def lookup_decls_by_name(
        self, module_id: UInt32, name: StringSpan[_]
    ) -> List[DeclId]:
        """Return all declarations in `module_id` matching `name` (handles overloads).
        """
        var target_hash = fnv1a_64(name.as_bytes())
        var idx = self.name_index()
        var pos = self._lower_bound_name_hash(target_hash)
        var out = List[DeclId]()
        # Within equal name_hash, entries are ordered by module_id ascending.
        while pos < len(idx) and idx[pos].name_hash == target_hash:
            var ent = idx[pos]
            if ent.module_id > module_id:
                break
            if ent.module_id == module_id:
                var s = self.get_str(ent.name_sym)
                if s.as_bytes() == name.as_bytes():
                    out.append(DeclId(ent.decl_id))
            pos += 1
        return out^

    def lookup_decl_by_name(
        self, module_id: UInt32, name: StringSpan[_]
    ) -> Optional[DeclId]:
        """Return first declaration in `module_id` matching `name`, or `None`.
        """
        var target_hash = fnv1a_64(name.as_bytes())
        var idx = self.name_index()
        var pos = self._lower_bound_name_hash(target_hash)
        while pos < len(idx) and idx[pos].name_hash == target_hash:
            var ent = idx[pos]
            if ent.module_id > module_id:
                break
            if ent.module_id == module_id:
                var s = self.get_str(ent.name_sym)
                if s.as_bytes() == name.as_bytes():
                    return Optional(DeclId(ent.decl_id))
            pos += 1
        return None

    def lookup_decls_by_name_global(self, name: StringSpan[_]) -> List[DeclId]:
        """Return all declarations across all modules matching `name`."""
        var target_hash = fnv1a_64(name.as_bytes())
        var idx = self.name_index()
        var pos = self._lower_bound_name_hash(target_hash)
        var out = List[DeclId]()
        while pos < len(idx) and idx[pos].name_hash == target_hash:
            var ent = idx[pos]
            var s = self.get_str(ent.name_sym)
            if s.as_bytes() == name.as_bytes():
                out.append(DeclId(ent.decl_id))
            pos += 1
        return out^

    def _lower_bound_subject(self, subject_decl: UInt32) -> Int:
        var idx = self.conformance_index()
        var lo = 0
        var hi = len(idx)
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            if idx[mid].subject_decl < subject_decl:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def conforms_lookup(
        self, subject_decl: UInt32, trait_decl: UInt32
    ) -> Optional[FlatConformanceRecord]:
        """O(log N) conformance lookup for `(subject_decl, trait_decl)`."""
        var idx = self.conformance_index()
        var lo = 0
        var hi = len(idx)
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            var ent = idx[mid]
            if ent.subject_decl < subject_decl or (
                ent.subject_decl == subject_decl and ent.trait_decl < trait_decl
            ):
                lo = mid + 1
            else:
                hi = mid
        if lo < len(idx):
            var found = idx[lo]
            if (
                found.subject_decl == subject_decl
                and found.trait_decl == trait_decl
            ):
                return self.conformance_record(found.conformance_idx)
        return None

    def conformances_for_subject[
        o: Origin, //
    ](ref[o] self, subject_decl: UInt32) -> Span[
        FlatConformanceIndexEntry, ImmOrigin(o)
    ]:
        """Return contiguous zero-copy slice of all conformances for `subject_decl`.
        """
        var idx = self.conformance_index()
        var start = self._lower_bound_subject(subject_decl)
        var end = start
        while end < len(idx) and idx[end].subject_decl == subject_decl:
            end += 1
        if end == start:
            return Span[FlatConformanceIndexEntry, ImmOrigin(o)]()
        var ptr = ImmPointer[FlatConformanceIndexEntry, ImmOrigin(o)](
            unsafe_from_address=Int(idx.unsafe_ptr())
            + start * size_of[FlatConformanceIndexEntry]()
        )
        return Span[FlatConformanceIndexEntry, ImmOrigin(o)](
            unsafe_ptr=ptr, length=end - start
        )

    def _lower_bound_import_module(self, module_id: UInt32) -> Int:
        var imps = self.imports()
        var lo = 0
        var hi = len(imps)
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            if imps[mid].module_id < module_id:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def imports_for_module[
        o: Origin, //
    ](ref[o] self, module_id: UInt32) -> Span[FlatImportRecord, ImmOrigin(o)]:
        """Return contiguous zero-copy slice of all imports recorded for `module_id`.
        """
        var imps = self.imports()
        var start = self._lower_bound_import_module(module_id)
        var end = start
        while end < len(imps) and imps[end].module_id == module_id:
            end += 1
        if end == start:
            return Span[FlatImportRecord, ImmOrigin(o)]()
        var ptr = ImmPointer[FlatImportRecord, ImmOrigin(o)](
            unsafe_from_address=Int(imps.unsafe_ptr())
            + start * size_of[FlatImportRecord]()
        )
        return Span[FlatImportRecord, ImmOrigin(o)](
            unsafe_ptr=ptr, length=end - start
        )

    def decl_meta(self, decl_id: UInt32) -> Optional[FlatDeclMetaRecord]:
        """O(log N) binary search over sparse `SEC_DECL_META` sorted by `decl_id`.
        """
        if decl_id == INVALID_RAW_ID:
            return None
        var dms = self.decl_metas()
        var lo = 0
        var hi = len(dms)
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            var cur_id = dms[mid].decl_id
            if cur_id < decl_id:
                lo = mid + 1
            elif cur_id > decl_id:
                hi = mid
            else:
                return Optional(dms[mid])
        return None

    # -- Two-tier origin bridge --

    def as_origin_table_view(self) -> OriginTable:
        """Create a zero-copy `OriginTable` reading `TIER_BASE` directly from mmap.

        Safety contract: caller must keep this `FrozenBaseImage` (or another
        clone sharing its `FrozenArc`) alive for the lifetime of the returned
        `OriginTable` and any `fork_local()` descendants.
        """
        comptime assert size_of[OriginRecord]() == size_of[FlatOriginRecord]()
        var o_sl = self._arc.get().origins
        var m_sl = self._arc.get().origin_members
        var base = self.base_addr()
        var rec_ptr = ImmPointer[OriginRecord, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=base + o_sl.offset
        )
        var mem_ptr = ImmPointer[OriginRef, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=base + m_sl.offset
        )
        return OriginTable.from_base_views(
            rec_ptr, o_sl.count, mem_ptr, m_sl.count
        )

    # -- Alias-preserving formatting over zero-copy mmap records --

    @staticmethod
    def _pow_lhs_needs_parens(op: ParamOpKind, is_neg: Bool) -> Bool:
        if is_neg:
            return True
        if (
            op == ParamOpKind.POW
            or op == ParamOpKind.NEG
            or op == ParamOpKind.POS
            or op == ParamOpKind.BIT_NOT
            or op == ParamOpKind.NOT
        ):
            return True
        return (
            op == ParamOpKind.ADD
            or op == ParamOpKind.SUB
            or op == ParamOpKind.MUL
            or op == ParamOpKind.DIV
            or op == ParamOpKind.FLOOR_DIV
            or op == ParamOpKind.MOD
            or op == ParamOpKind.BIT_AND
            or op == ParamOpKind.BIT_OR
            or op == ParamOpKind.BIT_XOR
            or op == ParamOpKind.SHL
            or op == ParamOpKind.SHR
            or op == ParamOpKind.LOG_AND
            or op == ParamOpKind.LOG_OR
            or op == ParamOpKind.EQ
            or op == ParamOpKind.NE
            or op == ParamOpKind.LT
            or op == ParamOpKind.LE
            or op == ParamOpKind.GT
            or op == ParamOpKind.GE
            or op == ParamOpKind.SELECT
        )

    @staticmethod
    def _pow_rhs_needs_parens(op: ParamOpKind) -> Bool:
        if op == ParamOpKind.NOT:
            return True
        return (
            op == ParamOpKind.ADD
            or op == ParamOpKind.SUB
            or op == ParamOpKind.MUL
            or op == ParamOpKind.DIV
            or op == ParamOpKind.FLOOR_DIV
            or op == ParamOpKind.MOD
            or op == ParamOpKind.BIT_AND
            or op == ParamOpKind.BIT_OR
            or op == ParamOpKind.BIT_XOR
            or op == ParamOpKind.SHL
            or op == ParamOpKind.SHR
            or op == ParamOpKind.LOG_AND
            or op == ParamOpKind.LOG_OR
            or op == ParamOpKind.EQ
            or op == ParamOpKind.NE
            or op == ParamOpKind.LT
            or op == ParamOpKind.LE
            or op == ParamOpKind.GT
            or op == ParamOpKind.GE
            or op == ParamOpKind.SELECT
        )

    def format_param_expr(
        self, expr_id: UInt32, depth: Int = 0, quote_strings: Bool = True
    ) -> String:
        """Format a `FlatParamExprRecord` directly from zero-copy mmap tables.
        """
        if depth > 16 or expr_id == INVALID_RAW_ID:
            return String("")
        var opt = self.param_expr_record(expr_id)
        if not opt:
            return String("")
        var node = opt.unsafe_value()
        var op = ParamOpKind(node.op)
        if op == ParamOpKind.INT_CONST:
            return String(Int64(node.payload))
        if op == ParamOpKind.BOOL_CONST:
            return String("True" if node.payload != 0 else "False")
        if op == ParamOpKind.STRING_CONST:
            if node.sym_id != INVALID_RAW_ID:
                if quote_strings:
                    return String('"', String(self.get_str(node.sym_id)), '"')
                return String(self.get_str(node.sym_id))
            return String('""' if quote_strings else "")
        if op == ParamOpKind.DTYPE_CONST:
            if node.sym_id != INVALID_RAW_ID:
                return String(self.get_str(node.sym_id))
            return String("DType")
        if op == ParamOpKind.UNIT_CONST:
            return String("None")
        if op == ParamOpKind.PARAM_REF or op == ParamOpKind.UNKNOWN_SYMBOLIC:
            if node.sym_id != INVALID_RAW_ID:
                return String(self.get_str(node.sym_id))
            return String("")
        if op == ParamOpKind.DEBRUIJN:
            var d = node.payload >> UInt64(32)
            var i = node.payload & UInt64(0xFFFF_FFFF)
            return String(t"#{d}.{i}")
        var args = self.param_expr_args_slice(node)
        if op == ParamOpKind.TUPLE:
            var out = String("(")
            for i in range(len(args)):
                if i > 0:
                    out.write(", ")
                out.write(
                    self.format_param_expr(args[i], depth + 1, quote_strings)
                )
            out.write(")")
            return out^
        if op == ParamOpKind.LIST:
            var out = String("[")
            for i in range(len(args)):
                if i > 0:
                    out.write(", ")
                out.write(
                    self.format_param_expr(args[i], depth + 1, quote_strings)
                )
            out.write("]")
            return out^
        if op == ParamOpKind.SELECT and len(args) == 3:
            var c_s = self.format_param_expr(args[0], depth + 1, quote_strings)
            var t_s = self.format_param_expr(args[1], depth + 1, quote_strings)
            var f_s = self.format_param_expr(args[2], depth + 1, quote_strings)
            return String(t"{t_s} if {c_s} else {f_s}")
        if op == ParamOpKind.APPLY and node.sym_id != INVALID_RAW_ID:
            var fn_s = String(self.get_str(node.sym_id))
            if len(args) == 0:
                return String(t"{fn_s}()")
            var out = String(fn_s, "(")
            for i in range(len(args)):
                if i > 0:
                    out.write(", ")
                out.write(
                    self.format_param_expr(args[i], depth + 1, quote_strings)
                )
            out.write(")")
            return out^
        if len(args) == 1:
            var a0 = self.format_param_expr(args[0], depth + 1, quote_strings)
            if op == ParamOpKind.NOT:
                return String(t"not {a0}")
            if op == ParamOpKind.NEG:
                return String(t"-{a0}")
            if op == ParamOpKind.BIT_NOT:
                return String(t"~{a0}")
            if op == ParamOpKind.POS:
                return String(t"+{a0}")
        if len(args) == 2:
            var lhs = self.format_param_expr(args[0], depth + 1, quote_strings)
            var rhs = self.format_param_expr(args[1], depth + 1, quote_strings)
            if op == ParamOpKind.ADD:
                return String(t"{lhs} + {rhs}")
            if op == ParamOpKind.SUB:
                return String(t"{lhs} - {rhs}")
            if op == ParamOpKind.MUL:
                return String(t"{lhs} * {rhs}")
            if op == ParamOpKind.DIV:
                return String(t"{lhs} / {rhs}")
            if op == ParamOpKind.FLOOR_DIV:
                return String(t"{lhs} // {rhs}")
            if op == ParamOpKind.MOD:
                return String(t"{lhs} % {rhs}")
            if op == ParamOpKind.POW:
                var l_op = ParamOpKind.UNKNOWN_SYMBOLIC
                var l_neg = lhs.startswith("-")
                if case .some(l_rec) = self.param_expr_record(args[0]):
                    l_op = ParamOpKind(l_rec.op)
                    if (
                        l_op == ParamOpKind.INT_CONST
                        and Int64(l_rec.payload) < 0
                    ):
                        l_neg = True
                var r_op = ParamOpKind.UNKNOWN_SYMBOLIC
                if case .some(r_rec) = self.param_expr_record(args[1]):
                    r_op = ParamOpKind(r_rec.op)
                if Self._pow_lhs_needs_parens(l_op, l_neg):
                    lhs = String("(", lhs, ")")
                if Self._pow_rhs_needs_parens(r_op):
                    rhs = String("(", rhs, ")")
                return String(t"{lhs} ** {rhs}")
            if op == ParamOpKind.BIT_AND:
                return String(t"{lhs} & {rhs}")
            if op == ParamOpKind.BIT_OR:
                return String(t"{lhs} | {rhs}")
            if op == ParamOpKind.BIT_XOR:
                return String(t"{lhs} ^ {rhs}")
            if op == ParamOpKind.SHL:
                return String(t"{lhs} << {rhs}")
            if op == ParamOpKind.SHR:
                return String(t"{lhs} >> {rhs}")
            if op == ParamOpKind.EQ:
                return String(t"{lhs} == {rhs}")
            if op == ParamOpKind.NE:
                return String(t"{lhs} != {rhs}")
            if op == ParamOpKind.LT:
                return String(t"{lhs} < {rhs}")
            if op == ParamOpKind.LE:
                return String(t"{lhs} <= {rhs}")
            if op == ParamOpKind.GT:
                return String(t"{lhs} > {rhs}")
            if op == ParamOpKind.GE:
                return String(t"{lhs} >= {rhs}")
            if op == ParamOpKind.LOG_AND:
                return String(t"{lhs} and {rhs}")
            if op == ParamOpKind.LOG_OR:
                return String(t"{lhs} or {rhs}")
        if node.sym_id != INVALID_RAW_ID:
            return String(self.get_str(node.sym_id))
        return String(op.as_str())

    def format_type(self, type_id: UInt32, depth: Int = 0) -> String:
        """Format a `FlatTypeRecord` preserving `ALIAS_REF` names (e.g. `Int`).
        """
        if depth > 16 or type_id == INVALID_RAW_ID:
            return String("")
        var opt = self.type_record(type_id)
        if not opt:
            return String("")
        var rec = opt.unsafe_value()
        var k = CoreTypeKind(rec.kind)
        if k == CoreTypeKind.ERROR_TYPE:
            return String("<error>")
        if k == CoreTypeKind.VOID:
            return String("None")
        if k == CoreTypeKind.NEVER:
            return String("Never")
        if k == CoreTypeKind.BOOL:
            return String("Bool")
        if k == CoreTypeKind.INT_LITERAL:
            return String("IntLiteral")
        if k == CoreTypeKind.FLOAT_LITERAL:
            return String("FloatLiteral")
        if k == CoreTypeKind.STRING_LITERAL:
            return String("StringLiteral")
        if k == CoreTypeKind.INT:
            var prefix = (
                "UInt" if (rec.flags & TYPE_FLAG_UNSIGNED) != 0 else "Int"
            )
            if rec.aux > 0:
                return String(t"{prefix}{rec.aux}")
            return String(prefix)
        if k == CoreTypeKind.FLOAT:
            if rec.aux > 0:
                return String(t"Float{rec.aux}")
            return String("Float")
        if k == CoreTypeKind.DTYPE:
            if rec.name_sym != INVALID_RAW_ID:
                return String(self.get_str(rec.name_sym))
            return String("DType")
        if (
            k == CoreTypeKind.ALIAS_REF
            or k == CoreTypeKind.STRUCT
            or k == CoreTypeKind.TRAIT
            or k == CoreTypeKind.UNION
            or k == CoreTypeKind.ENUM
            or k == CoreTypeKind.MODULE
            or k == CoreTypeKind.TYPE_PARAM
        ):
            var name = String(self.get_str(rec.name_sym))
            var children = self.type_children_slice(rec)
            var p_args = self.type_param_args_slice(rec)
            if len(children) == 0 and len(p_args) == 0:
                return name^
            var out = name^
            out.write("[")
            var emitted = 0
            for i in range(len(children)):
                if emitted > 0:
                    out.write(", ")
                out.write(self.format_type(children[i], depth + 1))
                emitted += 1
            for i in range(len(p_args)):
                if emitted > 0:
                    out.write(", ")
                out.write(
                    self.format_param_expr(
                        p_args[i], depth + 1, quote_strings=False
                    )
                )
                emitted += 1
            out.write("]")
            return out^
        if k == CoreTypeKind.SIMD:
            var elem_s = self.format_type(rec.primary_type, depth + 1)
            if rec.param_expr != INVALID_RAW_ID:
                var w = self.format_param_expr(rec.param_expr, depth + 1)
                if w.byte_length() > 0:
                    return String(t"SIMD[{elem_s}, {w}]")
            return String(t"SIMD[{elem_s}]")
        if k == CoreTypeKind.FN:
            var out = String("def(")
            var children = self.type_children_slice(rec)
            for i in range(len(children)):
                if i > 0:
                    out.write(", ")
                out.write(self.format_type(children[i], depth + 1))
            out.write(")")
            if (rec.flags & TYPE_FLAG_RAISES) != 0:
                out.write(" raises")
            if rec.primary_type != INVALID_RAW_ID:
                out.write(" -> ")
                out.write(self.format_type(rec.primary_type, depth + 1))
            return out^
        if k == CoreTypeKind.REF:
            var inner = self.format_type(rec.primary_type, depth + 1)
            if rec.param_expr != INVALID_RAW_ID:
                var origin_s = self.format_param_expr(
                    rec.param_expr, depth + 1, quote_strings=False
                )
                if origin_s.byte_length() > 0:
                    return String(t"ref[{origin_s}] {inner}")
            return String(t"ref {inner}")
        if k == CoreTypeKind.POINTER:
            var inner = self.format_type(rec.primary_type, depth + 1)
            return String(t"Pointer[{inner}]")
        if k == CoreTypeKind.TUPLE:
            var out = String("Tuple[")
            var children = self.type_children_slice(rec)
            for i in range(len(children)):
                if i > 0:
                    out.write(", ")
                out.write(self.format_type(children[i], depth + 1))
            out.write("]")
            return out^
        if k == CoreTypeKind.LIST_TYPE:
            var inner = self.format_type(rec.primary_type, depth + 1)
            return String(t"List[{inner}]")
        if k == CoreTypeKind.ARRAY:
            var inner = self.format_type(rec.primary_type, depth + 1)
            return String(t"InlineArray[{inner}]")
        if k == CoreTypeKind.META_TYPE:
            var inner = self.format_type(rec.primary_type, depth + 1)
            return String(t"type[{inner}]")
        if k == CoreTypeKind.VARIADIC_PACK:
            var inner = self.format_type(rec.primary_type, depth + 1)
            return String(t"*{inner}")
        _ = TYPE_FLAG_ASYNC
        return String(k.as_str())


# ===-----------------------------------------------------------------------===#
# Composite base image hashing and CoreModule merging (Option A)
# ===-----------------------------------------------------------------------===#

# Shared schema salt bumped whenever composite base-image lowering or merge
# semantics change (used by both `engine/driver.mojo` and `lsp/workspace_config.mojo`).
comptime BASE_IMAGE_SCHEMA_SALT: StaticString = "mov4-base-v10"


@always_inline
def _fnv1a_64_str_lp(h: UInt64, s: StringSpan[_]) -> UInt64:
    """Hash a length-prefixed UTF-8 byte sequence to prevent concatenation collisions."""
    var acc = fnv1a_64_u32(h, UInt32(s.byte_length()))
    return fnv1a_64_extend(acc, s.as_bytes())


def compute_composite_base_source_sha(
    std_hdr: MPKGHeader,
    std_path: String,
    extra_hdrs: List[MPKGHeader],
    extra_paths: List[String],
    schema_salt: StaticString = BASE_IMAGE_SCHEMA_SALT,
) -> UInt64:
    """Compute lockstep FNV-1a 64-bit cache key for `std.mojoc` + extra `.mojoc` archives.

    Every variable-length string field is length-prefixed via `_fnv1a_64_str_lp`,
    paths are canonicalized via `canonicalize_mojoc_path`, and both
    `len(extra_hdrs)` and `len(extra_paths)` are hashed (with tagged tail
    entries if lengths ever differ) so the function stays total and injective
    without trapping.
    """
    var h = FNV1A_64_OFFSET_BASIS
    h = _fnv1a_64_str_lp(h, schema_salt)
    h = fnv1a_64_u32(h, FLAT_FORMAT_VERSION)
    h = _fnv1a_64_str_lp(h, MODULAR_SOURCE_TAG)
    h = fnv1a_64_u32(h, UInt32(std_hdr.format_version))
    h = fnv1a_64_u64(h, std_hdr.uncompressed_size)
    h = _fnv1a_64_str_lp(h, std_hdr.mlir_checksum)
    h = _fnv1a_64_str_lp(h, std_hdr.mojo_version.display())
    h = _fnv1a_64_str_lp(h, canonicalize_mojoc_path(std_path))

    var nh = len(extra_hdrs)
    var np = len(extra_paths)
    h = fnv1a_64_u64(h, UInt64(nh))
    h = fnv1a_64_u64(h, UInt64(np))
    var n = nh if nh < np else np
    for i in range(n):
        ref eh = extra_hdrs[i]
        h = fnv1a_64_u32(h, UInt32(0))
        h = fnv1a_64_u32(h, UInt32(eh.format_version))
        h = fnv1a_64_u64(h, eh.uncompressed_size)
        h = _fnv1a_64_str_lp(h, eh.mlir_checksum)
        h = _fnv1a_64_str_lp(h, eh.mojo_version.display())
        h = _fnv1a_64_str_lp(h, canonicalize_mojoc_path(extra_paths[i]))
    for i in range(n, nh):
        ref eh = extra_hdrs[i]
        h = fnv1a_64_u32(h, UInt32(1))
        h = fnv1a_64_u32(h, UInt32(eh.format_version))
        h = fnv1a_64_u64(h, eh.uncompressed_size)
        h = _fnv1a_64_str_lp(h, eh.mlir_checksum)
        h = _fnv1a_64_str_lp(h, eh.mojo_version.display())
    for i in range(n, np):
        h = fnv1a_64_u32(h, UInt32(2))
        h = _fnv1a_64_str_lp(h, canonicalize_mojoc_path(extra_paths[i]))
    return h


@always_inline
def _map_sym_raw(raw: UInt32, sym_map: List[SymId]) -> UInt32:
    if raw == INVALID_RAW_ID or Int(raw) >= len(sym_map):
        return INVALID_RAW_ID
    return sym_map[Int(raw)].raw


@always_inline
def _map_sym_id(id: SymId, sym_map: List[SymId]) -> SymId:
    if not id.is_valid() or Int(id.raw) >= len(sym_map):
        return SymId.INVALID
    return sym_map[Int(id.raw)]


@always_inline
def _map_mod_id(id: ModuleId, mod_map: List[ModuleId]) -> ModuleId:
    if not id.is_valid() or Int(id.raw) >= len(mod_map):
        return ModuleId.INVALID
    return mod_map[Int(id.raw)]


@always_inline
def _map_decl_raw(raw: UInt32, decl_map: List[DeclId]) -> UInt32:
    if raw == INVALID_RAW_ID or Int(raw) >= len(decl_map):
        return INVALID_RAW_ID
    return decl_map[Int(raw)].raw


@always_inline
def _map_decl_id(id: DeclId, decl_map: List[DeclId]) -> DeclId:
    if not id.is_valid() or Int(id.raw) >= len(decl_map):
        return DeclId.INVALID
    return decl_map[Int(id.raw)]


@always_inline
def _map_origin_ref(oref: OriginRef, origin_map: List[OriginRef]) -> OriginRef:
    if (
        not oref.is_valid()
        or not oref.is_base()
        or Int(oref.index()) >= len(origin_map)
    ):
        return OriginRef.INVALID
    return origin_map[Int(oref.index())]


@always_inline
def _map_pe_raw(raw: UInt32, pe_map: List[ParamExprId]) -> UInt32:
    if raw == INVALID_RAW_ID or Int(raw) >= len(pe_map):
        return INVALID_RAW_ID
    return pe_map[Int(raw)].raw


@always_inline
def _map_pe_id(id: ParamExprId, pe_map: List[ParamExprId]) -> ParamExprId:
    if not id.is_valid() or Int(id.raw) >= len(pe_map):
        return ParamExprId.INVALID
    return pe_map[Int(id.raw)]


@always_inline
def _map_type_raw(raw: UInt32, type_map: List[TypeId]) -> UInt32:
    if raw == INVALID_RAW_ID:
        return INVALID_RAW_ID
    if raw == UInt32(0) or Int(raw) >= len(type_map):
        return ERROR_TYPE_ID.raw
    return type_map[Int(raw)].raw


@always_inline
def _map_type_id(id: TypeId, type_map: List[TypeId]) -> TypeId:
    if not id.is_valid():
        return TypeId.INVALID
    if id == ERROR_TYPE_ID or Int(id.raw) >= len(type_map):
        return ERROR_TYPE_ID
    return type_map[Int(id.raw)]


def _append_remapped_constraints(
    mut dst: CoreModule,
    src: CoreModule,
    src_start: UInt32,
    src_count: UInt32,
    type_map: List[TypeId],
    pe_map: List[ParamExprId],
    decl_map: List[DeclId],
) -> Tuple[UInt32, UInt32]:
    if src_count == UInt32(0):
        return (UInt32(0), UInt32(0))
    var out_start = UInt32(len(dst.constraints))
    var out_count = UInt32(0)
    var st = Int(src_start)
    var n = Int(src_count)
    for i in range(n):
        if st + i >= len(src.constraints):
            break
        var c = src.constraints[st + i]
        var mc = ConstraintSpec(
            kind=c.kind,
            flags=c.flags,
            reserved=c.reserved,
            lhs_type=_map_type_id(c.lhs_type, type_map),
            rhs_type=_map_type_id(c.rhs_type, type_map),
            prop_expr=_map_pe_id(c.prop_expr, pe_map),
            subject_decl=_map_decl_id(c.subject_decl, decl_map),
            trait_decl=_map_decl_id(c.trait_decl, decl_map),
        )
        _ = dst.add_constraint(mc)
        out_count += UInt32(1)
    return (out_start, out_count)


def _import_dedup_key(imp: CoreImportRecord) -> String:
    return String(
        imp.module_id.raw,
        "|",
        imp.source_module.raw,
        "|",
        imp.source_name.raw,
        "|",
        imp.export_name.raw,
        "|",
        imp.relative_level,
        "|",
        imp.flags,
        "|",
        imp.reserved,
    )


def merge_core_module_into(mut dst: CoreModule, src: CoreModule):
    """Merge `src` into `dst` producing a single valid composite `CoreModule`.

    Covers all 24 serialized fields of `CoreModule` (skipping unserialized
    `error_provenance`):
    - Remaps `strings`, `modules` (reusing matching `qualified_name`), and
      `decls` (overload-safe reuse of `DECL_FLAG_EXTERNAL` or unique
      non-`EXTENSION`, non-`FN` matches in pre-existing modules).
    - Cycle-safely re-interns `origins` (`TIER_BASE` only, routing `UNION`
      through `intern_base_union`), `param_exprs` (via `_intern_node` so
      sentinel nodes dedup and `PARAM_FLAG_UNSIGNED` is preserved), and `types`
      (mapping `ERROR_TYPE_ID = 0 -> 0` and remapping `CoreTypeRecord.aux` for
      `CoreTypeKind.FN` `raises_type`).
    - Emits `params`, `args`, `fields`, `constraints`, `conformances`, and
      `decl_metas` per non-reused declaration so reused stubs never duplicate
      sub-tables.
    - Remaps and appends SSA/region tables (`value_types`, `value_origins`,
      `operands`, `result_values`, `block_args`, `block_ops`, `region_blocks`,
      `op_regions`, `blocks`, `regions`, `ops`).
    - Deduplicates `imports` for pre-existing modules.
    """
    if dst.origins.is_base_frozen():
        abort("merge_core_module_into() called on frozen dst OriginTable")

    # 1. StringInterner
    var n_str = len(src.strings)
    var sym_map = List[SymId](capacity=n_str)
    for i in range(n_str):
        sym_map.append(dst.strings.intern(src.strings.resolve(SymId(UInt32(i)))))

    # 2. Modules (2-pass so forward parent_module references resolve cleanly)
    var dst_mod_by_fq = Dict[String, ModuleId]()
    for i in range(len(dst.modules)):
        var fq = dst.resolve_str(dst.modules[i].qualified_name)
        if fq.byte_length() > 0 and fq not in dst_mod_by_fq:
            dst_mod_by_fq[fq] = dst.modules[i].module_id

    var n_mod = len(src.modules)
    var mod_map = List[ModuleId](capacity=n_mod)
    var mod_existed = List[Bool](capacity=n_mod)
    var existed_dst_mod_ids = Set[UInt32]()
    for i in range(n_mod):
        var m = src.modules[i]
        var fq = src.resolve_str(m.qualified_name)
        if fq.byte_length() > 0:
            if case .some(existing_mid) = dst_mod_by_fq.find(fq):
                mod_map.append(existing_mid)
                mod_existed.append(True)
                existed_dst_mod_ids.add(existing_mid.raw)
                continue
        var new_mid = dst.add_module(
            name=_map_sym_id(m.name, sym_map),
            qualified_name=_map_sym_id(m.qualified_name, sym_map),
            parent_module=ModuleId.INVALID,
            file_id=FileId.INVALID,
            flags=m.flags,
        )
        if fq.byte_length() > 0:
            dst_mod_by_fq[fq] = new_mid
        mod_map.append(new_mid)
        mod_existed.append(False)

    for i in range(n_mod):
        if mod_existed[i]:
            continue
        var pm = src.modules[i].parent_module
        if pm.is_valid() and Int(pm.raw) < n_mod:
            var dst_idx = Int(mod_map[i].raw)
            dst.modules[dst_idx].parent_module = mod_map[Int(pm.raw)]

    # 3. Decls Pass 1 — overload-safe ID allocation
    var dst_decl_by_key = Dict[String, DeclId]()
    var dst_decl_key_ambig = Set[String]()
    for i in range(len(dst.decls)):
        var d = dst.decls[i]
        if (d.flags & DECL_FLAG_EXTERNAL) != UInt32(0):
            continue
        if d.kind == CoreDeclKind.EXTENSION:
            continue
        var fq = dst.resolve_str(d.qualified_name)
        if fq.byte_length() == 0:
            continue
        var key = String(d.kind.code, ":", fq)
        if key in dst_decl_key_ambig:
            continue
        if key in dst_decl_by_key:
            dst_decl_key_ambig.add(key)
        else:
            dst_decl_by_key[key] = d.decl_id

    var n_decl = len(src.decls)
    var decl_map = List[DeclId](capacity=n_decl)
    var decl_reused = List[Bool](capacity=n_decl)
    for i in range(n_decl):
        var d = src.decls[i]
        var is_ext = (d.flags & DECL_FLAG_EXTERNAL) != UInt32(0)
        var src_mod_existed = (
            d.module_id.is_valid()
            and Int(d.module_id.raw) < n_mod
            and mod_existed[Int(d.module_id.raw)]
        )
        var matched = False
        var match_id = DeclId.INVALID
        if d.kind != CoreDeclKind.EXTENSION and (
            is_ext or (src_mod_existed and d.kind != CoreDeclKind.FN)
        ):
            var fq = src.resolve_str(d.qualified_name)
            if fq.byte_length() > 0:
                var key = String(d.kind.code, ":", fq)
                if key not in dst_decl_key_ambig:
                    if case .some(existing_did) = dst_decl_by_key.find(key):
                        matched = True
                        match_id = existing_did
        if matched:
            decl_map.append(match_id)
            decl_reused.append(True)
        else:
            var new_did = dst.add_decl(CoreDecl())
            decl_map.append(new_did)
            decl_reused.append(False)

    # 4. Origins (TIER_BASE only, cycle-safe iterative DFS, UNION via intern_base_union)
    var n_orig = src.origins.base_len()
    var origin_map = List[OriginRef](length=n_orig, fill=OriginRef.INVALID)
    var origin_state = List[UInt8](length=n_orig, fill=UInt8(0))
    var o_stack_idx = List[Int]()
    var o_stack_phase = List[UInt8]()
    for start in range(n_orig):
        if origin_state[start] != UInt8(0):
            continue
        o_stack_idx.append(start)
        o_stack_phase.append(UInt8(0))
        while len(o_stack_idx) > 0:
            var idx = o_stack_idx.pop()
            var phase = o_stack_phase.pop()
            if phase == UInt8(0):
                if origin_state[idx] != UInt8(0):
                    continue
                origin_state[idx] = UInt8(1)
                o_stack_idx.append(idx)
                o_stack_phase.append(UInt8(1))
                var oref = OriginRef.from_base(UInt32(idx))
                if case .some(rec) = src.origins.get(oref):
                    if rec.kind == OriginKind.UNION:
                        var mems = src.origins.get_members(oref)
                        for mi in range(len(mems)):
                            var m = mems[mi]
                            if (
                                m.is_valid()
                                and m.is_base()
                                and Int(m.index()) < n_orig
                                and origin_state[Int(m.index())] == UInt8(0)
                            ):
                                o_stack_idx.append(Int(m.index()))
                                o_stack_phase.append(UInt8(0))
                    elif (
                        rec.parent.is_valid()
                        and rec.parent.is_base()
                        and Int(rec.parent.index()) < n_orig
                        and origin_state[Int(rec.parent.index())] == UInt8(0)
                    ):
                        o_stack_idx.append(Int(rec.parent.index()))
                        o_stack_phase.append(UInt8(0))
            else:
                if origin_state[idx] == UInt8(2):
                    continue
                var oref = OriginRef.from_base(UInt32(idx))
                if case .some(rec) = src.origins.get(oref):
                    if rec.kind == OriginKind.UNION:
                        var mems = src.origins.get_members(oref)
                        var mapped_mems = List[OriginRef](capacity=len(mems))
                        for mi in range(len(mems)):
                            var mm = _map_origin_ref(mems[mi], origin_map)
                            if mm.is_valid():
                                mapped_mems.append(mm)
                        origin_map[idx] = dst.origins.intern_base_union(
                            rec.mutability, mapped_mems
                        )
                    else:
                        var mapped = OriginRecord(
                            kind=rec.kind,
                            mutability=rec.mutability,
                            flags=rec.flags,
                            decl_id=_map_decl_raw(rec.decl_id, decl_map),
                            sym_id=_map_sym_raw(rec.sym_id, sym_map),
                            parent=_map_origin_ref(rec.parent, origin_map),
                            member_start=rec.member_start,
                            member_count=rec.member_count,
                            depth=rec.depth,
                            reserved=rec.reserved,
                        )
                        origin_map[idx] = dst.origins.intern_base(mapped)
                origin_state[idx] = UInt8(2)

    # 5. ParamExprStore (cycle-safe iterative DFS via _intern_node)
    var n_pe = len(src.param_exprs.nodes)
    var pe_map = List[ParamExprId](length=n_pe, fill=ParamExprId.INVALID)
    var pe_state = List[UInt8](length=n_pe, fill=UInt8(0))
    var p_stack_idx = List[Int]()
    var p_stack_phase = List[UInt8]()
    for start in range(n_pe):
        if pe_state[start] != UInt8(0):
            continue
        p_stack_idx.append(start)
        p_stack_phase.append(UInt8(0))
        while len(p_stack_idx) > 0:
            var idx = p_stack_idx.pop()
            var phase = p_stack_phase.pop()
            if phase == UInt8(0):
                if pe_state[idx] != UInt8(0):
                    continue
                pe_state[idx] = UInt8(1)
                p_stack_idx.append(idx)
                p_stack_phase.append(UInt8(1))
                var node = src.param_exprs.nodes[idx]
                var astart = Int(node.arg_start)
                var acnt = Int(node.arg_count)
                for ai in range(acnt):
                    if astart + ai >= len(src.param_exprs.args):
                        break
                    var a = src.param_exprs.args[astart + ai]
                    if (
                        a.is_valid()
                        and Int(a.raw) < n_pe
                        and pe_state[Int(a.raw)] == UInt8(0)
                    ):
                        p_stack_idx.append(Int(a.raw))
                        p_stack_phase.append(UInt8(0))
            else:
                if pe_state[idx] == UInt8(2):
                    continue
                var node = src.param_exprs.nodes[idx]
                var mapped_node = ParamExprNode(
                    op=node.op,
                    flags=node.flags,
                    sym_id=_map_sym_raw(node.sym_id, sym_map),
                    decl_id=_map_decl_raw(node.decl_id, decl_map),
                    arg_start=UInt32(0),
                    arg_count=UInt32(0),
                    aux=node.aux,
                    payload=node.payload,
                )
                var astart = Int(node.arg_start)
                var acnt = Int(node.arg_count)
                var mapped_args = List[ParamExprId](capacity=acnt)
                for ai in range(acnt):
                    if astart + ai >= len(src.param_exprs.args):
                        break
                    var ma = _map_pe_id(
                        src.param_exprs.args[astart + ai], pe_map
                    )
                    if ma.is_valid():
                        mapped_args.append(ma)
                pe_map[idx] = dst.param_exprs._intern_node(
                    mapped_node, mapped_args
                )
                pe_state[idx] = UInt8(2)

    # 6. CoreTypeStore (slot 0 -> ERROR_TYPE_ID; cycle-safe DFS; remaps FN.aux)
    var n_ty = len(src.types.records)
    var type_map = List[TypeId](length=n_ty, fill=ERROR_TYPE_ID)
    var ty_state = List[UInt8](length=n_ty, fill=UInt8(0))
    if n_ty > 0:
        type_map[0] = ERROR_TYPE_ID
        ty_state[0] = UInt8(2)
    var t_stack_idx = List[Int]()
    var t_stack_phase = List[UInt8]()
    for start in range(1, n_ty):
        if ty_state[start] != UInt8(0):
            continue
        t_stack_idx.append(start)
        t_stack_phase.append(UInt8(0))
        while len(t_stack_idx) > 0:
            var idx = t_stack_idx.pop()
            var phase = t_stack_phase.pop()
            if phase == UInt8(0):
                if ty_state[idx] != UInt8(0):
                    continue
                ty_state[idx] = UInt8(1)
                t_stack_idx.append(idx)
                t_stack_phase.append(UInt8(1))
                var rec = src.types.records[idx]
                if (
                    rec.primary_type != INVALID_RAW_ID
                    and rec.primary_type != UInt32(0)
                    and Int(rec.primary_type) < n_ty
                    and ty_state[Int(rec.primary_type)] == UInt8(0)
                ):
                    t_stack_idx.append(Int(rec.primary_type))
                    t_stack_phase.append(UInt8(0))
                if (
                    rec.kind == CoreTypeKind.FN
                    and rec.aux != INVALID_RAW_ID
                    and rec.aux != UInt32(0)
                    and Int(rec.aux) < n_ty
                    and ty_state[Int(rec.aux)] == UInt8(0)
                ):
                    t_stack_idx.append(Int(rec.aux))
                    t_stack_phase.append(UInt8(0))
                var cstart = Int(rec.child_start)
                var ccnt = Int(rec.child_count)
                for ci in range(ccnt):
                    if cstart + ci >= len(src.types.children):
                        break
                    var ch = src.types.children[cstart + ci]
                    if (
                        ch.is_valid()
                        and ch != ERROR_TYPE_ID
                        and Int(ch.raw) < n_ty
                        and ty_state[Int(ch.raw)] == UInt8(0)
                    ):
                        t_stack_idx.append(Int(ch.raw))
                        t_stack_phase.append(UInt8(0))
            else:
                if ty_state[idx] == UInt8(2):
                    continue
                var rec = src.types.records[idx]
                var mapped_aux = rec.aux
                if rec.kind == CoreTypeKind.FN and rec.aux != INVALID_RAW_ID:
                    mapped_aux = _map_type_raw(rec.aux, type_map)
                var mapped_rec = CoreTypeRecord(
                    kind=rec.kind,
                    flags=rec.flags,
                    decl_id=_map_decl_raw(rec.decl_id, decl_map),
                    name_sym=_map_sym_raw(rec.name_sym, sym_map),
                    primary_type=_map_type_raw(rec.primary_type, type_map),
                    origin=_map_origin_ref(rec.origin, origin_map),
                    param_expr=_map_pe_raw(rec.param_expr, pe_map),
                    child_start=UInt32(0),
                    child_count=UInt32(0),
                    param_start=UInt32(0),
                    param_count=UInt32(0),
                    aux=mapped_aux,
                    reserved=rec.reserved,
                )
                var cstart = Int(rec.child_start)
                var ccnt = Int(rec.child_count)
                var mapped_children = List[TypeId](capacity=ccnt)
                for ci in range(ccnt):
                    if cstart + ci >= len(src.types.children):
                        break
                    mapped_children.append(
                        _map_type_id(src.types.children[cstart + ci], type_map)
                    )
                var pstart = Int(rec.param_start)
                var pcnt = Int(rec.param_count)
                var mapped_params = List[ParamExprId](capacity=pcnt)
                for pi in range(pcnt):
                    if pstart + pi >= len(src.types.param_args):
                        break
                    mapped_params.append(
                        _map_pe_id(src.types.param_args[pstart + pi], pe_map)
                    )
                type_map[idx] = dst.types.intern(
                    mapped_rec, mapped_children, mapped_params
                )
                ty_state[idx] = UInt8(2)

    # 7. `error_provenance` intentionally skipped (unserialized in MOV4BASE v1).

    # 8-13. SSA/region tables (compute bases before populating decl body_region)
    var val_base = UInt32(len(dst.value_types))
    var op_base = UInt32(len(dst.ops))
    var blk_base = UInt32(len(dst.blocks))
    var reg_base = UInt32(len(dst.regions))
    var operand_base = UInt32(len(dst.operands))
    var res_val_base = UInt32(len(dst.result_values))
    var blk_arg_base = UInt32(len(dst.block_args))
    var blk_op_base = UInt32(len(dst.block_ops))
    var reg_blk_base = UInt32(len(dst.region_blocks))
    var op_reg_base = UInt32(len(dst.op_regions))

    for i in range(len(src.value_types)):
        dst.value_types.append(_map_type_id(src.value_types[i], type_map))
    for i in range(len(src.value_origins)):
        dst.value_origins.append(
            _map_origin_ref(src.value_origins[i], origin_map)
        )
    for i in range(len(src.operands)):
        var v = src.operands[i]
        dst.operands.append(
            ValueId(v.raw + val_base) if v.is_valid() else ValueId.INVALID
        )
    for i in range(len(src.result_values)):
        var v = src.result_values[i]
        dst.result_values.append(
            ValueId(v.raw + val_base) if v.is_valid() else ValueId.INVALID
        )
    for i in range(len(src.block_args)):
        var v = src.block_args[i]
        dst.block_args.append(
            ValueId(v.raw + val_base) if v.is_valid() else ValueId.INVALID
        )
    for i in range(len(src.block_ops)):
        var o = src.block_ops[i]
        dst.block_ops.append(
            OpId(o.raw + op_base) if o.is_valid() else OpId.INVALID
        )
    for i in range(len(src.region_blocks)):
        var b = src.region_blocks[i]
        dst.region_blocks.append(
            BlockId(b.raw + blk_base) if b.is_valid() else BlockId.INVALID
        )
    for i in range(len(src.op_regions)):
        var r = src.op_regions[i]
        dst.op_regions.append(
            RegionId(r.raw + reg_base) if r.is_valid() else RegionId.INVALID
        )
    for i in range(len(src.blocks)):
        var b = src.blocks[i]
        dst.blocks.append(
            CoreBlock(
                arg_start=(
                    b.arg_start + blk_arg_base
                    if b.arg_count > UInt32(0)
                    else UInt32(0)
                ),
                arg_count=b.arg_count,
                op_start=(
                    b.op_start + blk_op_base
                    if b.op_count > UInt32(0)
                    else UInt32(0)
                ),
                op_count=b.op_count,
            )
        )
    for i in range(len(src.regions)):
        var r = src.regions[i]
        dst.regions.append(
            CoreRegion(
                parent_op=(
                    OpId(r.parent_op.raw + op_base)
                    if r.parent_op.is_valid()
                    else OpId.INVALID
                ),
                parent_decl=_map_decl_id(r.parent_decl, decl_map),
                block_start=(
                    r.block_start + reg_blk_base
                    if r.block_count > UInt32(0)
                    else UInt32(0)
                ),
                block_count=r.block_count,
            )
        )
    for i in range(len(src.ops)):
        var o = src.ops[i]
        dst.ops.append(
            CoreOp(
                kind=o.kind,
                dialect=o.dialect,
                flags=o.flags,
                type_id=_map_type_id(o.type_id, type_map),
                origin=_map_origin_ref(o.origin, origin_map),
                callee_decl=_map_decl_id(o.callee_decl, decl_map),
                name_sym=_map_sym_id(o.name_sym, sym_map),
                param_expr=_map_pe_id(o.param_expr, pe_map),
                operand_start=(
                    o.operand_start + operand_base
                    if o.operand_count > UInt32(0)
                    else UInt32(0)
                ),
                operand_count=o.operand_count,
                result_start=(
                    o.result_start + res_val_base
                    if o.result_count > UInt32(0)
                    else UInt32(0)
                ),
                result_count=o.result_count,
                region_start=(
                    o.region_start + op_reg_base
                    if o.region_count > UInt32(0)
                    else UInt32(0)
                ),
                region_count=o.region_count,
                span_start=o.span_start,
                span_end=o.span_end,
                reserved0=o.reserved0,
                reserved1=o.reserved1,
            )
        )

    # 14. Decls Pass 2 + per-owner emission of params/args/fields/constraints/conformances
    for i in range(n_decl):
        if decl_reused[i]:
            continue
        var d = src.decls[i]

        var p_start = UInt32(0)
        var p_count = UInt32(0)
        if d.param_count > UInt32(0):
            p_start = UInt32(len(dst.params))
            var st = Int(d.param_start)
            for pi in range(Int(d.param_count)):
                if st + pi >= len(src.params):
                    break
                var p = src.params[st + pi]
                var pcr = _append_remapped_constraints(
                    dst,
                    src,
                    p.constraint_start,
                    p.constraint_count,
                    type_map,
                    pe_map,
                    decl_map,
                )
                _ = dst.add_param(
                    ParamSpec(
                        name=_map_sym_id(p.name, sym_map),
                        type_id=_map_type_id(p.type_id, type_map),
                        default_expr=_map_pe_id(p.default_expr, pe_map),
                        origin=_map_origin_ref(p.origin, origin_map),
                        flags=p.flags,
                        index=p.index,
                        constraint_start=pcr[0],
                        constraint_count=pcr[1],
                    )
                )
                p_count += UInt32(1)

        var a_start = UInt32(0)
        var a_count = UInt32(0)
        if d.arg_count > UInt32(0):
            a_start = UInt32(len(dst.args))
            var st = Int(d.arg_start)
            for ai in range(Int(d.arg_count)):
                if st + ai >= len(src.args):
                    break
                var a = src.args[st + ai]
                _ = dst.add_arg(
                    ArgSpec(
                        name=_map_sym_id(a.name, sym_map),
                        type_id=_map_type_id(a.type_id, type_map),
                        convention=a.convention,
                        flags=a.flags,
                        reserved=a.reserved,
                        origin=_map_origin_ref(a.origin, origin_map),
                        default_expr=_map_pe_id(a.default_expr, pe_map),
                        index=a.index,
                    )
                )
                a_count += UInt32(1)

        var f_start = UInt32(0)
        var f_count = UInt32(0)
        if d.field_count > UInt32(0):
            f_start = UInt32(len(dst.fields))
            var st = Int(d.field_start)
            for fi in range(Int(d.field_count)):
                if st + fi >= len(src.fields):
                    break
                var f = src.fields[st + fi]
                _ = dst.add_field(
                    FieldSpec(
                        name=_map_sym_id(f.name, sym_map),
                        type_id=_map_type_id(f.type_id, type_map),
                        default_expr=_map_pe_id(f.default_expr, pe_map),
                        origin=_map_origin_ref(f.origin, origin_map),
                        offset_index=f.offset_index,
                        flags=f.flags,
                    )
                )
                f_count += UInt32(1)

        var dcr = _append_remapped_constraints(
            dst,
            src,
            d.constraint_start,
            d.constraint_count,
            type_map,
            pe_map,
            decl_map,
        )

        var cf_start = UInt32(0)
        var cf_count = UInt32(0)
        if d.conformance_count > UInt32(0):
            cf_start = UInt32(len(dst.conformances))
            var st = Int(d.conformance_start)
            for ci in range(Int(d.conformance_count)):
                if st + ci >= len(src.conformances):
                    break
                var cf = src.conformances[st + ci]
                var ccr = _append_remapped_constraints(
                    dst,
                    src,
                    cf.constraint_start,
                    cf.constraint_count,
                    type_map,
                    pe_map,
                    decl_map,
                )
                _ = dst.add_conformance(
                    ConformanceSpec(
                        subject_decl=_map_decl_id(cf.subject_decl, decl_map),
                        trait_decl=_map_decl_id(cf.trait_decl, decl_map),
                        subject_type=_map_type_id(cf.subject_type, type_map),
                        trait_type=_map_type_id(cf.trait_type, type_map),
                        kind=cf.kind,
                        flags=cf.flags,
                        reserved=cf.reserved,
                        constraint_start=ccr[0],
                        constraint_count=ccr[1],
                    )
                )
                cf_count += UInt32(1)

        var new_did = decl_map[i]
        dst.decls[Int(new_did.raw)] = CoreDecl(
            decl_id=new_did,
            kind=d.kind,
            visibility=d.visibility,
            reserved=d.reserved,
            flags=d.flags,
            name=_map_sym_id(d.name, sym_map),
            qualified_name=_map_sym_id(d.qualified_name, sym_map),
            module_id=_map_mod_id(d.module_id, mod_map),
            parent_decl=_map_decl_id(d.parent_decl, decl_map),
            type_id=(
                _map_type_id(d.type_id, type_map)
                if d.type_id.is_valid()
                else TypeId.INVALID
            ),
            return_type=(
                _map_type_id(d.return_type, type_map)
                if d.return_type.is_valid()
                else TypeId.INVALID
            ),
            raises_type=(
                _map_type_id(d.raises_type, type_map)
                if d.raises_type.is_valid()
                else TypeId.INVALID
            ),
            value_expr=(
                _map_pe_id(d.value_expr, pe_map)
                if d.value_expr.is_valid()
                else ParamExprId.INVALID
            ),
            param_start=p_start,
            param_count=p_count,
            arg_start=a_start,
            arg_count=a_count,
            field_start=f_start,
            field_count=f_count,
            constraint_start=dcr[0],
            constraint_count=dcr[1],
            conformance_start=cf_start,
            conformance_count=cf_count,
            body_region=(
                RegionId(d.body_region.raw + reg_base)
                if d.body_region.is_valid()
                else RegionId.INVALID
            ),
            span_start=d.span_start,
            span_end=d.span_end,
            file_id=d.file_id,
        )

    # 15. Imports (skip exact duplicates for pre-existing modules)
    var existing_imports = Set[String]()
    if len(existed_dst_mod_ids) > 0:
        for i in range(len(dst.imports)):
            var imp = dst.imports[i]
            if imp.module_id.raw in existed_dst_mod_ids:
                existing_imports.add(_import_dedup_key(imp))
    for i in range(len(src.imports)):
        var imp = src.imports[i]
        var src_mod_existed = (
            imp.module_id.is_valid()
            and Int(imp.module_id.raw) < n_mod
            and mod_existed[Int(imp.module_id.raw)]
        )
        var mapped_imp = CoreImportRecord(
            module_id=_map_mod_id(imp.module_id, mod_map),
            source_module=_map_sym_id(imp.source_module, sym_map),
            source_name=_map_sym_id(imp.source_name, sym_map),
            export_name=_map_sym_id(imp.export_name, sym_map),
            relative_level=imp.relative_level,
            flags=imp.flags,
            reserved=imp.reserved,
        )
        if src_mod_existed:
            var k = _import_dedup_key(mapped_imp)
            if k in existing_imports:
                continue
            existing_imports.add(k)
        _ = dst.add_import(mapped_imp)

    # 16. DeclMetas (skip reused decls)
    for i in range(len(src.decl_metas)):
        var dm = src.decl_metas[i]
        if not dm.decl_id.is_valid() or Int(dm.decl_id.raw) >= n_decl:
            continue
        if decl_reused[Int(dm.decl_id.raw)]:
            continue
        _ = dst.add_decl_meta(
            CoreDeclMeta(
                decl_id=decl_map[Int(dm.decl_id.raw)],
                deprecated_sym=_map_sym_id(dm.deprecated_sym, sym_map),
                replacement_sym=_map_sym_id(dm.replacement_sym, sym_map),
                since_version_sym=_map_sym_id(dm.since_version_sym, sym_map),
            )
        )
