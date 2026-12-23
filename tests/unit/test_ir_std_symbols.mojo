"""Unit tests for Tier-A `WellKnownSyms` (`ir/interner.mojo`) and Tier-B `StdSymbols` (`ir/std_symbols.mojo`)."""

from std.collections import List
from std.os.path import dirname, isdir
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import (
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
)
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    FileSpan,
    ModuleId,
    ScopeId,
    SliceSpan,
)
from mo_check.ir.interner import StringInterner, WellKnownSyms
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import TypeKind
from mo_check.loader.decl_bridge import DeclMaterializer, ScopeBuilder
from mo_check.mojoc.materializer import MojocArenas
from mo_check.mojoc.mpkg import (
    detect_active_std_mojoc_header,
    find_default_std_mojoc_path,
)


def _assert_sym(
    mut interner: StringInterner, expected_id: UInt32, expected_str: String
) raises:
    assert_equal(interner.resolve(expected_id), expected_str)
    assert_equal(interner.intern(expected_str), expected_id)


def test_well_known_syms_exact_order() raises:
    """Every `WellKnownSyms` `SYM_*` constant matches `interner.intern(expected_str)`.
    """
    var interner = StringInterner()
    assert_equal(interner.count(), WellKnownSyms.SYM_WELL_KNOWN_COUNT)

    # 0..14 (original reserved symbols + contiguous float MLIR syms)
    _assert_sym(interner, WellKnownSyms.SYM_EMPTY, "")
    _assert_sym(interner, WellKnownSyms.SYM_CONSTANTS_FIELD, "__constants__")
    _assert_sym(interner, WellKnownSyms.SYM_SUBTREE_MAGIC, "__subtree__")
    _assert_sym(interner, WellKnownSyms.SYM_SELF, "self")
    _assert_sym(interner, WellKnownSyms.SYM_SELF_TYPE, "Self")
    _assert_sym(interner, WellKnownSyms.SYM_INIT, "__init__")
    _assert_sym(interner, WellKnownSyms.SYM_DEINIT, "__deinit__")
    _assert_sym(interner, WellKnownSyms.SYM_WILDCARD, "_")
    _assert_sym(interner, WellKnownSyms.SYM_VALUE, "value")
    _assert_sym(interner, WellKnownSyms.SYM_BF16, "bf16")
    _assert_sym(interner, WellKnownSyms.SYM_F16, "f16")
    _assert_sym(interner, WellKnownSyms.SYM_F32, "f32")
    _assert_sym(interner, WellKnownSyms.SYM_F64, "f64")
    _assert_sym(interner, WellKnownSyms.SYM_F80, "f80")
    _assert_sym(interner, WellKnownSyms.SYM_F128, "f128")

    # Contiguous float MLIR range 9..14 preserved
    assert_false(StringInterner.is_float_mlir_sym(WellKnownSyms.SYM_VALUE))
    assert_true(StringInterner.is_float_mlir_sym(WellKnownSyms.SYM_BF16))
    assert_true(StringInterner.is_float_mlir_sym(WellKnownSyms.SYM_F16))
    assert_true(StringInterner.is_float_mlir_sym(WellKnownSyms.SYM_F32))
    assert_true(StringInterner.is_float_mlir_sym(WellKnownSyms.SYM_F64))
    assert_true(StringInterner.is_float_mlir_sym(WellKnownSyms.SYM_F80))
    assert_true(StringInterner.is_float_mlir_sym(WellKnownSyms.SYM_F128))
    assert_false(StringInterner.is_float_mlir_sym(WellKnownSyms.SYM_STD))

    # 15..30 (syntax / module / special)
    _assert_sym(interner, WellKnownSyms.SYM_STD, "std")
    _assert_sym(interner, WellKnownSyms.SYM_BUILTIN, "builtin")
    _assert_sym(interner, WellKnownSyms.SYM_PRELUDE, "prelude")
    _assert_sym(interner, WellKnownSyms.SYM_UNDERSCORE_SELF, "_Self")
    _assert_sym(interner, WellKnownSyms.SYM_MUT, "mut")
    _assert_sym(interner, WellKnownSyms.SYM_ORIGIN, "origin")
    _assert_sym(interner, WellKnownSyms.SYM_ORIGIN_OF, "origin_of")
    _assert_sym(interner, WellKnownSyms.SYM_DUNDER_ORIGIN_OF, "__origin_of")
    _assert_sym(interner, WellKnownSyms.SYM_MLIR_ATTR, "__mlir_attr")
    _assert_sym(interner, WellKnownSyms.SYM_MLIR_TYPE, "__mlir_type")
    _assert_sym(interner, WellKnownSyms.SYM_MLIR_OP, "__mlir_op")
    _assert_sym(interner, WellKnownSyms.SYM_ERROR_FIELD, "__error__")
    _assert_sym(interner, WellKnownSyms.SYM_RESULT_FIELD, "__result__")
    _assert_sym(interner, WellKnownSyms.SYM_CONFORMANCE, "conformance")
    _assert_sym(interner, WellKnownSyms.SYM_NONE_LOWER, "none")
    _assert_sym(interner, WellKnownSyms.SYM_SOME_LOWER, "some")

    # 31..61 (dunders & lifecycle / operators)
    _assert_sym(interner, WellKnownSyms.SYM_DEL, "__del__")
    _assert_sym(interner, WellKnownSyms.SYM_COPYINIT, "__copyinit__")
    _assert_sym(interner, WellKnownSyms.SYM_MOVEINIT, "__moveinit__")
    _assert_sym(interner, WellKnownSyms.SYM_GETITEM, "__getitem__")
    _assert_sym(interner, WellKnownSyms.SYM_GETITEM_PARAM, "__getitem_param__")
    _assert_sym(interner, WellKnownSyms.SYM_SETITEM, "__setitem__")
    _assert_sym(interner, WellKnownSyms.SYM_GETATTR, "__getattr__")
    _assert_sym(interner, WellKnownSyms.SYM_GETATTR_PARAM, "__getattr_param__")
    _assert_sym(interner, WellKnownSyms.SYM_SETATTR, "__setattr__")
    _assert_sym(interner, WellKnownSyms.SYM_CALL, "__call__")
    _assert_sym(interner, WellKnownSyms.SYM_LEN, "__len__")
    _assert_sym(interner, WellKnownSyms.SYM_BOOL, "__bool__")
    _assert_sym(interner, WellKnownSyms.SYM_MLIR_BOOL, "__mlir_bool__")
    _assert_sym(interner, WellKnownSyms.SYM_MLIR_INDEX, "__mlir_index__")
    _assert_sym(interner, WellKnownSyms.SYM_ITER, "__iter__")
    _assert_sym(interner, WellKnownSyms.SYM_NEXT, "__next__")
    _assert_sym(interner, WellKnownSyms.SYM_ENTER, "__enter__")
    _assert_sym(interner, WellKnownSyms.SYM_EXIT, "__exit__")
    _assert_sym(interner, WellKnownSyms.SYM_CONTAINS, "__contains__")
    _assert_sym(interner, WellKnownSyms.SYM_EQ, "__eq__")
    _assert_sym(interner, WellKnownSyms.SYM_NE, "__ne__")
    _assert_sym(interner, WellKnownSyms.SYM_LT, "__lt__")
    _assert_sym(interner, WellKnownSyms.SYM_LE, "__le__")
    _assert_sym(interner, WellKnownSyms.SYM_GT, "__gt__")
    _assert_sym(interner, WellKnownSyms.SYM_GE, "__ge__")
    _assert_sym(interner, WellKnownSyms.SYM_HASH, "__hash__")
    _assert_sym(interner, WellKnownSyms.SYM_ADD, "__add__")
    _assert_sym(interner, WellKnownSyms.SYM_SUB, "__sub__")
    _assert_sym(interner, WellKnownSyms.SYM_MUL, "__mul__")
    _assert_sym(interner, WellKnownSyms.SYM_MERGE_WITH, "__merge_with__")
    _assert_sym(interner, WellKnownSyms.SYM_LIST_LITERAL, "__list_literal__")

    # 62..78 (protocol / origin / enum / decorator members)
    _assert_sym(interner, WellKnownSyms.SYM_LENGTH, "length")
    _assert_sym(interner, WellKnownSyms.SYM_SIZE, "size")
    _assert_sym(interner, WellKnownSyms.SYM_VALUES, "values")
    _assert_sym(interner, WellKnownSyms.SYM_KEYS, "keys")
    _assert_sym(interner, WellKnownSyms.SYM_DTYPE, "dtype")
    _assert_sym(interner, WellKnownSyms.SYM_ELEMENT_TYPES, "element_types")
    _assert_sym(interner, WellKnownSyms.SYM_IS_MUTABLE, "is_mutable")
    _assert_sym(interner, WellKnownSyms.SYM_ELT_IS_MUTABLE, "elt_is_mutable")
    _assert_sym(interner, WellKnownSyms.SYM_CONTAINS_LOWER, "contains")
    _assert_sym(interner, WellKnownSyms.SYM_UNSAFE_MUT_CAST, "unsafe_mut_cast")
    _assert_sym(
        interner, WellKnownSyms.SYM_UNSAFE_ORIGIN_CAST, "unsafe_origin_cast"
    )
    _assert_sym(
        interner, WellKnownSyms.SYM_GET_OWNED_INTERIOR, "_get_owned_interior"
    )
    _assert_sym(interner, WellKnownSyms.SYM_GET_ELEMENT, "_get_element")
    _assert_sym(
        interner,
        WellKnownSyms.SYM_UNSAFE_GET_ENUM_PAYLOAD,
        "_unsafe_get_enum_payload",
    )
    _assert_sym(interner, WellKnownSyms.SYM_MLIR_ORIGIN, "_mlir_origin")
    _assert_sym(interner, WellKnownSyms.SYM_MLIR_VALUE, "_mlir_value")
    _assert_sym(interner, WellKnownSyms.SYM_OF_UPPER, "Of")

    # 79..92 (target / platform / define helpers)
    _assert_sym(interner, WellKnownSyms.SYM_IS_MACOS, "is_macos")
    _assert_sym(interner, WellKnownSyms.SYM_IS_LINUX, "is_linux")
    _assert_sym(interner, WellKnownSyms.SYM_IS_WINDOWS, "is_windows")
    _assert_sym(interner, WellKnownSyms.SYM_IS_ARM, "is_arm")
    _assert_sym(interner, WellKnownSyms.SYM_IS_X86, "is_x86")
    _assert_sym(interner, WellKnownSyms.SYM_IS_GPU, "is_gpu")
    _assert_sym(interner, WellKnownSyms.SYM_IS_NVIDIA_GPU, "is_nvidia_gpu")
    _assert_sym(interner, WellKnownSyms.SYM_IS_AMD_GPU, "is_amd_gpu")
    _assert_sym(interner, WellKnownSyms.SYM_IS_APPLE_GPU, "is_apple_gpu")
    _assert_sym(interner, WellKnownSyms.SYM_HAS_ACCEL, "has_accelerator")
    _assert_sym(interner, WellKnownSyms.SYM_IS_DEFINED, "is_defined")
    _assert_sym(interner, WellKnownSyms.SYM_GET_DEFINED_INT, "get_defined_int")
    _assert_sym(
        interner, WellKnownSyms.SYM_GET_DEFINED_BOOL, "get_defined_bool"
    )
    _assert_sym(
        interner, WellKnownSyms.SYM_GET_DEFINED_STRING, "get_defined_string"
    )

    # 93..100 (variadic / reflection / comptime intrinsics)
    _assert_sym(interner, WellKnownSyms.SYM_REFLECT, "reflect")
    _assert_sym(interner, WellKnownSyms.SYM_CONFORMS_TO, "conforms_to")
    _assert_sym(interner, WellKnownSyms.SYM_DOWNCAST, "downcast")
    _assert_sym(interner, WellKnownSyms.SYM_MATERIALIZE, "materialize")
    _assert_sym(interner, WellKnownSyms.SYM_EXTERNAL_CALL, "external_call")
    _assert_sym(interner, WellKnownSyms.SYM_ABORT, "abort")
    _assert_sym(interner, WellKnownSyms.SYM_UNREACHABLE, "unreachable")
    _assert_sym(
        interner, WellKnownSyms.SYM_EXPLICIT_DESTROY, "explicit_destroy"
    )

    # 101..123 (additional hot protocol / target / origin helpers)
    _assert_sym(interner, WellKnownSyms.SYM_TYPE_OF, "type_of")
    _assert_sym(interner, WellKnownSyms.SYM_DUNDER_TYPE_OF, "__type_of")
    _assert_sym(interner, WellKnownSyms.SYM_EQUALS_LOWER, "equals")
    _assert_sym(interner, WellKnownSyms.SYM_SUBTREE_UNDER, "_subtree")
    _assert_sym(interner, WellKnownSyms.SYM_UPCAST, "upcast")
    _assert_sym(interner, WellKnownSyms.SYM_REVERSE, "reverse")
    _assert_sym(interner, WellKnownSyms.SYM_TS, "Ts")
    _assert_sym(interner, WellKnownSyms.SYM_OF_LOWER, "of")
    _assert_sym(
        interner, WellKnownSyms.SYM_GET_DEFINED_DTYPE, "get_defined_dtype"
    )
    _assert_sym(interner, WellKnownSyms.SYM_IS_64BIT, "is_64bit")
    _assert_sym(interner, WellKnownSyms.SYM_IS_32BIT, "is_32bit")
    _assert_sym(interner, WellKnownSyms.SYM_IS_CPU, "is_cpu")
    _assert_sym(interner, WellKnownSyms.SYM_IS_RISCV, "is_riscv")
    _assert_sym(
        interner, WellKnownSyms.SYM_IS_APPLE_SILICON, "is_apple_silicon"
    )
    _assert_sym(interner, WellKnownSyms.SYM_IS_ACCELERATOR, "is_accelerator")
    _assert_sym(interner, WellKnownSyms.SYM_IS_METAL, "is_metal")
    _assert_sym(
        interner,
        WellKnownSyms.SYM_HAS_NVIDIA_GPU_ACCEL,
        "has_nvidia_gpu_accelerator",
    )
    _assert_sym(
        interner,
        WellKnownSyms.SYM_HAS_AMD_GPU_ACCEL,
        "has_amd_gpu_accelerator",
    )
    _assert_sym(
        interner,
        WellKnownSyms.SYM_HAS_APPLE_GPU_ACCEL,
        "has_apple_gpu_accelerator",
    )
    _assert_sym(interner, WellKnownSyms.SYM_IS_TRIPLE, "is_triple")
    _assert_sym(
        interner, WellKnownSyms.SYM_INTERIOR_ORIGIN_UNDER, "_InteriorOrigin"
    )
    _assert_sym(interner, WellKnownSyms.SYM_LEN_LOWER, "len")
    _assert_sym(interner, WellKnownSyms.SYM_ALL_CONFORMS_TO, "all_conforms_to")

    # Interning all 124 well-known strings added 0 new entries
    assert_equal(interner.count(), WellKnownSyms.SYM_WELL_KNOWN_COUNT)


def test_std_symbols_unmounted_safe() raises:
    """Unmounted (`mounted == False`) returns `.none` / `0` / `False` cleanly.
    """
    var arenas = MojocArenas()
    assert_false(arenas.std_symbols.mounted)
    assert_true(
        arenas.std_symbols.kind_of_decl(DeclId(0)) == StdSymbolKind.none
    )
    assert_true(
        arenas.std_symbols.kind_of_decl(DeclId.INVALID) == StdSymbolKind.none
    )
    assert_false(arenas.std_symbols.is_std_decl(DeclId(0)))
    assert_false(arenas.std_symbols.is_std_trait(DeclId(0)))
    assert_equal(arenas.std_symbols.trait_bit(DeclId(0)), UInt64(0))

    var dm = DeclMaterializer()
    dm.pg.disable_prebuilt_packages = True
    var diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var src = (
        "struct Span:\n"
        "    pass\n"
        "struct List:\n"
        "    pass\n"
        "trait Copyable:\n"
        "    pass\n"
    )
    var fid = dm.files.register_file(
        "nostd.mojo", src, mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("nostd"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    assert_false(dm.arenas.std_symbols.mounted)
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope
    var span_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("Span")
    )[0]
    var list_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("List")
    )[0]
    var copy_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("Copyable")
    )[0]
    assert_true(
        dm.arenas.std_symbols.kind_of_decl(span_d) == StdSymbolKind.none
    )
    assert_true(
        dm.arenas.std_symbols.kind_of_decl(list_d) == StdSymbolKind.none
    )
    assert_true(
        dm.arenas.std_symbols.kind_of_decl(copy_d) == StdSymbolKind.none
    )
    assert_equal(dm.arenas.std_symbols.trait_bit(copy_d), UInt64(0))
    var span_tid = dm.arenas.types.intern(
        TypeKind.struct_type(span_d, SliceSpan.EMPTY)
    )
    assert_true(
        dm.arenas.std_symbols.kind_of_type(span_tid, dm.arenas.types)
        == StdSymbolKind.none
    )
    assert_false(dm.arenas.std_symbols.is_std_type(span_tid, dm.arenas.types))


def test_std_symbols_rename_resilience() raises:
    """Canonical Mojo 1.3.0 names and legacy aliases collapse to identical kinds.
    """
    var arenas = MojocArenas()

    def _alloc_std(mut a: MojocArenas, kind: DeclKind, name: String) -> DeclId:
        var sym = a.interner.intern(name)
        var d = a.decls.alloc_decl(
            DeclEntry(
                kind,
                DeclOriginSource.mojo_source,
                DeclResolvedness.unparsed,
                sym,
                DeclId.INVALID,
                ModuleId.INVALID,
                ScopeId.INVALID,
                FileSpan.INVALID,
                False,
                DiagId.INVALID,
                DeclEntry.INVALID_ARENA_IDX,
                DeclEntry.INVALID_ARENA_IDX,
                0,
            )
        )
        a.std_symbols.register_std_decl(
            d, kind, sym, a.interner, a.types, a.param_exprs
        )
        return d

    # StringSpan / StringSlice
    var sslice = _alloc_std(arenas, DeclKind.alias_decl, "StringSlice")
    var sspan = _alloc_std(arenas, DeclKind.struct_decl, "StringSpan")
    assert_true(arenas.std_symbols.mounted)
    assert_true(
        arenas.std_symbols.kind_of_decl(sslice) == StdSymbolKind.string_span
    )
    assert_true(
        arenas.std_symbols.kind_of_decl(sspan) == StdSymbolKind.string_span
    )
    assert_equal(arenas.std_symbols.strings.string_span_decl, sspan)

    # ImmAnyOrigin / ImmutAnyOrigin / ImmUnsafeAnyOrigin
    var imma_leg = _alloc_std(arenas, DeclKind.alias_decl, "ImmutAnyOrigin")
    var imma_can = _alloc_std(arenas, DeclKind.alias_decl, "ImmAnyOrigin")
    var imma_uns = _alloc_std(arenas, DeclKind.alias_decl, "ImmUnsafeAnyOrigin")
    assert_true(
        arenas.std_symbols.kind_of_decl(imma_leg)
        == StdSymbolKind.imm_any_origin
    )
    assert_true(
        arenas.std_symbols.kind_of_decl(imma_can)
        == StdSymbolKind.imm_any_origin
    )
    assert_true(
        arenas.std_symbols.kind_of_decl(imma_uns)
        == StdSymbolKind.imm_any_origin
    )
    assert_equal(arenas.std_symbols.pointers.imm_any_origin_decl, imma_can)

    # Array / InlineArray
    var inl_arr = _alloc_std(arenas, DeclKind.alias_decl, "InlineArray")
    var arr = _alloc_std(arenas, DeclKind.struct_decl, "Array")
    assert_true(arenas.std_symbols.kind_of_decl(inl_arr) == StdSymbolKind.array)
    assert_true(arenas.std_symbols.kind_of_decl(arr) == StdSymbolKind.array)
    assert_equal(arenas.std_symbols.containers.array_decl, arr)

    # Import decls must NEVER populate primary_decl_for_kind (still classify via kind_of_decl/trait_bit)
    var ic_imp = _alloc_std(arenas, DeclKind.import_decl, "ImplicitlyCopyable")
    assert_true(
        arenas.std_symbols.kind_of_decl(ic_imp)
        == StdSymbolKind.implicitly_copyable
    )
    assert_equal(
        arenas.std_symbols.trait_bit(ic_imp),
        StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE,
    )
    assert_false(
        arenas.std_symbols.primary_decl_for_kind(
            StdSymbolKind.implicitly_copyable
        ).is_valid()
    )
    var ic_tr = _alloc_std(arenas, DeclKind.trait_decl, "ImplicitlyCopyable")
    assert_equal(
        arenas.std_symbols.primary_decl_for_kind(
            StdSymbolKind.implicitly_copyable
        ),
        ic_tr,
    )

    # Alias decls must NEVER populate *_tid with a malformed struct_type(alias_decl)
    var int_alias = _alloc_std(arenas, DeclKind.alias_decl, "Int")
    assert_equal(arenas.std_symbols.numeric.int_decl, int_alias)
    assert_false(arenas.std_symbols.numeric.int_tid.is_valid())
    var bool_struct = _alloc_std(arenas, DeclKind.struct_decl, "Bool")
    assert_equal(arenas.std_symbols.numeric.bool_decl, bool_struct)
    assert_true(arenas.std_symbols.numeric.bool_tid.is_valid())

    # Deinitable / ImplicitlyDestructible + EnumLike trait bits
    var imp_d = _alloc_std(
        arenas, DeclKind.alias_decl, "ImplicitlyDestructible"
    )
    var dein_d = _alloc_std(arenas, DeclKind.trait_decl, "Deinitable")
    var enum_d = _alloc_std(arenas, DeclKind.trait_decl, "EnumLike")
    assert_true(
        arenas.std_symbols.kind_of_decl(imp_d) == StdSymbolKind.deinitable
    )
    assert_true(
        arenas.std_symbols.kind_of_decl(dein_d) == StdSymbolKind.deinitable
    )
    assert_equal(
        arenas.std_symbols.trait_bit(imp_d), StdSymbols.TRAIT_BIT_DEINITABLE
    )
    assert_equal(
        arenas.std_symbols.trait_bit(dein_d), StdSymbols.TRAIT_BIT_DEINITABLE
    )
    assert_equal(arenas.std_symbols.traits.deinitable_decl, dein_d)
    assert_true(
        arenas.std_symbols.kind_of_decl(enum_d) == StdSymbolKind.enum_like
    )
    assert_equal(
        arenas.std_symbols.trait_bit(enum_d), StdSymbols.TRAIT_BIT_ENUM_LIKE
    )


def _configure_dm_std_mojoc() raises -> DeclMaterializer:
    var dm = DeclMaterializer()
    if case .some(hdr) = detect_active_std_mojoc_header():
        dm.pg.native_mojo_version = hdr.mojo_version.copy()
        dm.pg.native_mlir_checksum = hdr.mlir_checksum.copy()
        dm.pg.expected_mojo_version = hdr.mojo_version.copy()
        dm.pg.expected_mlir_checksum = hdr.mlir_checksum.copy()
    if case .some(std_path) = find_default_std_mojoc_path():
        dm.pg.bundled_std_mojoc_path = std_path.copy()
        dm.pg.include_dirs.append(dirname(std_path))
    return dm^


def _configure_dm_source_stdlib(stdlib_root: String) raises -> DeclMaterializer:
    var dm = DeclMaterializer()
    dm.pg.auto_import_dirs.append(stdlib_root)
    return dm^


def _resolve_std_symbol(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    prelude_name: String,
    fallback_path: List[String],
) raises -> DeclId:
    var sym = dm.arenas.interner.intern(prelude_name)
    var hits = dm.lookup_prelude_symbol(diag, sym)
    if len(hits) > 0:
        return dm._unwrap_import_resolving(diag, hits[0], FileSpan.INVALID)
    if len(fallback_path) > 0:
        if case .some(d) = dm.lookup_user_symbol_path(
            diag, "std", fallback_path
        ):
            return dm._unwrap_import_resolving(diag, d, FileSpan.INVALID)
    return DeclId.INVALID


def test_std_symbols_dual_mount_mojoc_and_source_symmetry() raises:
    """`StdSymbols` populates identically via `std.mojoc` AND `-I Mojo/stdlib`.
    """
    var stdlib_root = String("/Users/samuel/coding/mojo/modular/Mojo/stdlib")
    assert_true(
        isdir(stdlib_root),
        (
            "Expected local Mojo stdlib at"
            " /Users/samuel/coding/mojo/modular/Mojo/stdlib"
        ),
    )

    var dm_mojoc = _configure_dm_std_mojoc()
    var diag_m = DiagnosticEngine()
    var dm_src = _configure_dm_source_stdlib(stdlib_root)
    var diag_s = DiagnosticEngine()

    # Check representative symbols across all 7 groups (including Mojo 1.3.0 renames & EnumLike)
    var cases = List[Tuple[String, List[String], StdSymbolKind, UInt64]]()
    var empty_p = List[String]()
    cases.append(("Int", empty_p.copy(), StdSymbolKind.int_type, UInt64(0)))
    cases.append(("UInt", empty_p.copy(), StdSymbolKind.uint_type, UInt64(0)))
    cases.append(("Bool", empty_p.copy(), StdSymbolKind.bool_type, UInt64(0)))
    cases.append(("SIMD", empty_p.copy(), StdSymbolKind.simd, UInt64(0)))
    cases.append(("Scalar", empty_p.copy(), StdSymbolKind.scalar, UInt64(0)))
    cases.append(
        ("FloatLiteral", empty_p.copy(), StdSymbolKind.float_literal, UInt64(0))
    )
    cases.append(("DType", empty_p.copy(), StdSymbolKind.dtype, UInt64(0)))
    cases.append(
        ("AddressSpace", empty_p.copy(), StdSymbolKind.address_space, UInt64(0))
    )
    cases.append(("String", empty_p.copy(), StdSymbolKind.string, UInt64(0)))
    cases.append(
        (
            "StringLiteral",
            empty_p.copy(),
            StdSymbolKind.string_literal,
            UInt64(0),
        )
    )
    cases.append(
        ("StaticString", empty_p.copy(), StdSymbolKind.static_string, UInt64(0))
    )
    cases.append(
        ("StringSpan", empty_p.copy(), StdSymbolKind.string_span, UInt64(0))
    )
    var sslice_p: List[String] = [
        "collections",
        "string",
        "string_span",
        "StringSlice",
    ]
    cases.append(
        ("StringSlice", sslice_p^, StdSymbolKind.string_span, UInt64(0))
    )
    cases.append(("Pointer", empty_p.copy(), StdSymbolKind.pointer, UInt64(0)))
    cases.append(("Origin", empty_p.copy(), StdSymbolKind.origin, UInt64(0)))
    cases.append(
        ("MutOrigin", empty_p.copy(), StdSymbolKind.mut_origin, UInt64(0))
    )
    cases.append(
        ("ImmOrigin", empty_p.copy(), StdSymbolKind.imm_origin, UInt64(0))
    )
    cases.append(
        (
            "ImmAnyOrigin",
            empty_p.copy(),
            StdSymbolKind.imm_any_origin,
            UInt64(0),
        )
    )
    var imma_p: List[String] = ["origin", "ImmutAnyOrigin"]
    cases.append(
        ("ImmutAnyOrigin", imma_p^, StdSymbolKind.imm_any_origin, UInt64(0))
    )
    cases.append(("Tuple", empty_p.copy(), StdSymbolKind.tuple, UInt64(0)))
    cases.append(("List", empty_p.copy(), StdSymbolKind.list, UInt64(0)))
    cases.append(("Dict", empty_p.copy(), StdSymbolKind.dict, UInt64(0)))
    cases.append(("Array", empty_p.copy(), StdSymbolKind.array, UInt64(0)))
    cases.append(("Span", empty_p.copy(), StdSymbolKind.span, UInt64(0)))
    cases.append(
        ("Optional", empty_p.copy(), StdSymbolKind.optional, UInt64(0))
    )
    var tl_p: List[String] = ["builtin", "variadics", "TypeList"]
    cases.append(("TypeList", tl_p^, StdSymbolKind.type_list, UInt64(0)))
    var pl_p: List[String] = ["builtin", "variadics", "ParameterList"]
    cases.append(
        ("ParameterList", pl_p^, StdSymbolKind.parameter_list, UInt64(0))
    )
    cases.append(
        (
            "AnyType",
            empty_p.copy(),
            StdSymbolKind.any_type,
            StdSymbols.TRAIT_BIT_ANY_TYPE,
        )
    )
    cases.append(
        (
            "Movable",
            empty_p.copy(),
            StdSymbolKind.movable,
            StdSymbols.TRAIT_BIT_MOVABLE,
        )
    )
    cases.append(
        (
            "Copyable",
            empty_p.copy(),
            StdSymbolKind.copyable,
            StdSymbols.TRAIT_BIT_COPYABLE,
        )
    )
    cases.append(
        (
            "ImplicitlyCopyable",
            empty_p.copy(),
            StdSymbolKind.implicitly_copyable,
            StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE,
        )
    )
    cases.append(
        (
            "Deinitable",
            empty_p.copy(),
            StdSymbolKind.deinitable,
            StdSymbols.TRAIT_BIT_DEINITABLE,
        )
    )
    cases.append(
        (
            "TrivialRegisterPassable",
            empty_p.copy(),
            StdSymbolKind.trivial_register_passable,
            StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE,
        )
    )
    var enum_p: List[String] = ["builtin", "_enum", "EnumLike"]
    cases.append(
        (
            "EnumLike",
            enum_p^,
            StdSymbolKind.enum_like,
            StdSymbols.TRAIT_BIT_ENUM_LIKE,
        )
    )
    cases.append(
        ("NoneType", empty_p.copy(), StdSymbolKind.none_type, UInt64(0))
    )
    cases.append(("Never", empty_p.copy(), StdSymbolKind.never, UInt64(0)))
    cases.append(("Some", empty_p.copy(), StdSymbolKind.some, UInt64(0)))
    cases.append(("Error", empty_p.copy(), StdSymbolKind.error, UInt64(0)))
    var ct_p: List[String] = ["sys", "info", "CompilationTarget"]
    cases.append(
        (
            "CompilationTarget",
            ct_p^,
            StdSymbolKind.compilation_target,
            UInt64(0),
        )
    )
    var ref_p: List[String] = ["reflection", "Reflected"]
    cases.append(("Reflected", ref_p^, StdSymbolKind.reflected, UInt64(0)))

    for ci in range(len(cases)):
        var nm = cases[ci][0]
        var fb = cases[ci][1].copy()
        var want_k = cases[ci][2]
        var want_bit = cases[ci][3]

        var dm_d = _resolve_std_symbol(dm_mojoc, diag_m, nm, fb)
        var ds_d = _resolve_std_symbol(dm_src, diag_s, nm, fb)
        assert_true(dm_d.is_valid(), "std.mojoc failed to resolve " + nm)
        assert_true(ds_d.is_valid(), "-I Mojo/stdlib failed to resolve " + nm)
        assert_true(
            dm_mojoc.arenas.std_symbols.kind_of_decl(dm_d) == want_k,
            "std.mojoc StdSymbolKind mismatch for " + nm,
        )
        assert_true(
            dm_src.arenas.std_symbols.kind_of_decl(ds_d) == want_k,
            "-I Mojo/stdlib StdSymbolKind mismatch for " + nm,
        )
        assert_equal(
            dm_mojoc.arenas.std_symbols.trait_bit(dm_d),
            want_bit,
            "std.mojoc trait_bit mismatch for " + nm,
        )
        assert_equal(
            dm_src.arenas.std_symbols.trait_bit(ds_d),
            want_bit,
            "-I Mojo/stdlib trait_bit mismatch for " + nm,
        )
        var tid_m = dm_mojoc.arenas.types.intern(
            TypeKind.struct_type(dm_d, SliceSpan.EMPTY)
        )
        var tid_s = dm_src.arenas.types.intern(
            TypeKind.struct_type(ds_d, SliceSpan.EMPTY)
        )
        assert_true(
            dm_mojoc.arenas.std_symbols.kind_of_type(
                tid_m, dm_mojoc.arenas.types
            )
            == want_k
        )
        assert_true(
            dm_src.arenas.std_symbols.kind_of_type(tid_s, dm_src.arenas.types)
            == want_k
        )

    assert_true(dm_mojoc.arenas.std_symbols.mounted)
    assert_true(dm_src.arenas.std_symbols.mounted)
    assert_true(dm_mojoc.arenas.std_symbols.numeric.bool_decl.is_valid())
    assert_true(dm_src.arenas.std_symbols.numeric.bool_decl.is_valid())
    assert_true(dm_mojoc.arenas.std_symbols.containers.span_decl.is_valid())
    assert_true(dm_src.arenas.std_symbols.containers.span_decl.is_valid())
    assert_true(dm_mojoc.arenas.std_symbols.traits.copyable_decl.is_valid())
    assert_true(dm_src.arenas.std_symbols.traits.copyable_decl.is_valid())
    assert_equal(
        dm_mojoc.arenas.std_symbols.primary_decl_for_kind(
            StdSymbolKind.copyable
        ),
        dm_mojoc.arenas.std_symbols.traits.copyable_decl,
    )
    assert_equal(
        dm_src.arenas.std_symbols.primary_decl_for_kind(StdSymbolKind.span),
        dm_src.arenas.std_symbols.containers.span_decl,
    )
    assert_equal(
        StdSymbols.canonical_name(StdSymbolKind.mlir_type_struct),
        "__MLIRType",
    )
    assert_true(
        StdSymbols.classify_name("__MLIRType")[0]
        == StdSymbolKind.mlir_type_struct
    )


def _assert_user_shadowing_rejected(mut dm: DeclMaterializer) raises:
    var diag = DiagnosticEngine()
    # Mount std prelude first
    var std_list = dm.lookup_prelude_symbol(
        diag, dm.arenas.interner.intern("List")
    )
    assert_true(len(std_list) > 0)
    assert_true(dm.arenas.std_symbols.mounted)

    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var user_src = (
        "struct Span:\n"
        "    pass\n"
        "struct List:\n"
        "    pass\n"
        "struct Int:\n"
        "    pass\n"
        "trait Copyable:\n"
        "    pass\n"
        "trait Deinitable:\n"
        "    pass\n"
        "trait AnyType:\n"
        "    pass\n"
    )
    var fid = dm.files.register_file(
        "user_shadow.mojo", user_src, mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("user_shadow"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope
    var shadowed: List[String] = [
        "Span",
        "List",
        "Int",
        "Copyable",
        "Deinitable",
        "AnyType",
    ]
    for i in range(len(shadowed)):
        var nm = shadowed[i]
        var udecl = dm.arenas.scopes.lookup_local(
            mscope, dm.arenas.interner.intern(nm)
        )[0]
        assert_true(
            dm.arenas.std_symbols.kind_of_decl(udecl) == StdSymbolKind.none,
            "User-shadowed " + nm + " must have StdSymbolKind.none",
        )
        assert_true(
            dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                udecl, dm.arenas.decls, dm.arenas.interner
            )
            == StdSymbolKind.none,
            "User-shadowed " + nm + " must stay .none when std is mounted",
        )
        assert_false(dm.arenas.std_symbols.is_std_decl(udecl))
        assert_equal(dm.arenas.std_symbols.trait_bit(udecl), UInt64(0))
        assert_false(dm.arenas.std_symbols.is_std_trait(udecl))
        var utid = dm.arenas.types.intern(
            TypeKind.struct_type(udecl, SliceSpan.EMPTY)
        )
        assert_true(
            dm.arenas.std_symbols.kind_of_type(utid, dm.arenas.types)
            == StdSymbolKind.none
        )
        assert_false(dm.arenas.std_symbols.is_std_type(utid, dm.arenas.types))


def test_std_symbols_shadowing_safe() raises:
    """User `struct Span` / `struct List` / `trait Copyable` never match `StdSymbols`.
    """
    var dm_mojoc = _configure_dm_std_mojoc()
    _assert_user_shadowing_rejected(dm_mojoc)

    var stdlib_root = String("/Users/samuel/coding/mojo/modular/Mojo/stdlib")
    var dm_src = _configure_dm_source_stdlib(stdlib_root)
    _assert_user_shadowing_rejected(dm_src)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_ir_std_symbols", filter)
    runner.run(
        "test_well_known_syms_exact_order", test_well_known_syms_exact_order
    )
    runner.run(
        "test_std_symbols_unmounted_safe", test_std_symbols_unmounted_safe
    )
    runner.run(
        "test_std_symbols_rename_resilience", test_std_symbols_rename_resilience
    )
    runner.run(
        "test_std_symbols_dual_mount_mojoc_and_source_symmetry",
        test_std_symbols_dual_mount_mojoc_and_source_symmetry,
    )
    runner.run(
        "test_std_symbols_shadowing_safe", test_std_symbols_shadowing_safe
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
