"""Phase 1b/2 .mojoc DeclMaterializer backend, BytecodeRefWalker, dual symbol tables, and package mounting."""

from std.collections import Dict, ImmSpan, List, Optional
from mo_check.ir.arenas import IrArenas
from mo_check.ir.decls import (
    DeclArena,
    DeclBody,
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    DeclSignature,
    ScopeArena,
    ScopeKind,
    TypeConvention,
)
from mo_check.ir.ids import (
    ConformanceId,
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TraitRefId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena
from mo_check.ir.param_expr import PValue, ParamExprNode, ParamExprStore
from mo_check.ir.std_symbols import StdSymbols
from mo_check.ir.traits_ir import (
    ConformanceArena,
    ConformanceRecord,
    ConformanceSourceKind,
    ConformanceSpec,
    ConstraintArena,
    TraitRefArena,
    WitnessKind,
    WitnessRecord,
)
from mo_check.ir.types import FnMetadata, TypeArena, TypeKind
from .dialects import (
    DIALECT_BUILTIN,
    DIALECT_KGEN,
    DIALECT_LIT,
    DialectDecoderCache,
    KgenConformanceProps,
    KgenWitnessProps,
    LitAliasDeclProps,
    LitEnumCaseProps,
    LitExtensionDeclProps,
    LitFileModuleProps,
    LitFnProps,
    LitImportProps,
    LitPackageProps,
    LitStructDeclProps,
    LitStructFieldProps,
    LitTraitDeclProps,
    LitUnresolvedImportProps,
    LitUnresolvedWildcardImportProps,
    LitVarDeclProps,
    MojocSymbolResolver,
    extract_func_type_body_constraints,
    extract_trait_ref_ancestors,
    extract_trait_type_conformances,
    extract_type_signature_constraints,
    lower_attr_to_param_expr,
    lower_constraint_attr,
    lower_trait_symbol_attr,
    lower_type_attr_to_type_id,
    lower_type_to_type_id,
    resolve_kgen_struct_instance_name,
)
from .mlir_bytecode import (
    BytecodeHandleCodec,
    MLIRBytecodeFile,
    MojocOpKind,
    ParsedOpHeader,
    ParsedRegionHeader,
    op_name_str,
)
from .mpkg import MPKGHeader, MojoVersion, load_mpkg_mlir_buffer


def demangle_parameter_name(raw: StringSpan[_]) -> String:
    """Strip internal compiler backtick suffix matching KGENPogUtils.cpp:34-48.
    """
    var bytes = raw.as_bytes()
    for i in range(len(bytes)):
        if bytes[i] == UInt8(ord("`")):
            return String(raw[byte=0:i])
    return String(raw)


def demangle_fn_name(raw: StringSpan[_]) -> String:
    """Extract user-visible function name before signature mangling delimiters.
    """
    var bytes = raw.as_bytes()
    for i in range(len(bytes)):
        var b = bytes[i]
        if b == UInt8(ord("(")) or b == UInt8(ord("[")):
            return String(raw[byte=0:i])
    return String(raw)


comptime MojocArenas = IrArenas


struct MojocWalkScratch(Movable):
    """Transient per-walk scratch separated from frozen `MojocIndex`."""

    var visited_attr_types: Dict[UInt64, Bool]
    var active_walk_keys: Dict[UInt64, Bool]
    var active_decls: List[DeclId]

    def __init__(out self):
        self.visited_attr_types = Dict[UInt64, Bool]()
        self.active_walk_keys = Dict[UInt64, Bool]()
        self.active_decls = List[DeclId]()

    def clear(mut self):
        self.visited_attr_types.clear()
        self.active_walk_keys.clear()
        self.active_decls.clear()


struct MojocIndex(Movable):
    """Frozen `.mojoc` archive index and lookup tables with zero transient walk scratch.

    Owned inside immutable `FrozenArc[WorkspaceBase]` so `.mojoc` archives are
    decoded once per workspace/checksum and shared read-only across revisions.
    """

    var mounted_packages: List[MojocMountedPackage]
    var decl_to_archive: Dict[DeclId, UInt16]
    var decl_op_kinds: Dict[DeclId, MojocOpKind]
    var package_by_root_sym: Dict[UInt32, DeclId]
    var container_ml_sym_table: Dict[Tuple[DeclId, UInt32], DeclId]
    var func_symbol_map: Dict[String, DeclId]
    var conversion_thunks: Dict[UInt32, DeclId]
    var closure_stubs: Dict[UInt32, DeclId]
    var closure_trait_decl: DeclId
    var extension_table: Dict[Tuple[DeclId, UInt32], List[DeclId]]
    var container_param_scopes: Dict[DeclId, List[Tuple[UInt32, DeclId]]]

    def __init__(out self):
        self.mounted_packages = List[MojocMountedPackage]()
        self.decl_to_archive = Dict[DeclId, UInt16]()
        self.decl_op_kinds = Dict[DeclId, MojocOpKind]()
        self.package_by_root_sym = Dict[UInt32, DeclId]()
        self.container_ml_sym_table = Dict[Tuple[DeclId, UInt32], DeclId]()
        self.func_symbol_map = Dict[String, DeclId]()
        self.conversion_thunks = Dict[UInt32, DeclId]()
        self.closure_stubs = Dict[UInt32, DeclId]()
        self.closure_trait_decl = DeclId.INVALID
        self.extension_table = Dict[Tuple[DeclId, UInt32], List[DeclId]]()
        self.container_param_scopes = Dict[
            DeclId, List[Tuple[UInt32, DeclId]]
        ]()

    def lookup_root_package(self, root_sym: UInt32) -> Optional[DeclId]:
        return self.package_by_root_sym.find(root_sym)

    def lookup_ml_symbol(
        self, container: DeclId, mlir_sym_name_sym: UInt32
    ) -> Optional[DeclId]:
        return self.container_ml_sym_table.find((container, mlir_sym_name_sym))

    def lookup_func_symbol(self, sym_name: String) -> Optional[DeclId]:
        return self.func_symbol_map.find(sym_name)

    def archive_for_decl(self, decl_id: DeclId) -> Optional[UInt16]:
        return self.decl_to_archive.find(decl_id)

    def op_kind_for_decl(self, decl_id: DeclId) -> MojocOpKind:
        if case .some(k) = self.decl_op_kinds.find(decl_id):
            return k
        return MojocOpKind.unknown

    def lookup_extensions(
        self, target_decl: DeclId, member_sym: UInt32
    ) -> List[DeclId]:
        if case .some(exts) = self.extension_table.find(
            (target_decl, member_sym)
        ):
            return exts.copy()
        return List[DeclId]()

    def mounted_package_count(self) -> Int:
        return len(self.mounted_packages)


struct MojocArchive(Movable):
    """Loaded MPKG + MLIR24 bytecode archive and its decode cache."""

    var archive_idx: UInt16
    var path: String
    var header: MPKGHeader
    var bc: MLIRBytecodeFile
    var cache: DialectDecoderCache
    var root_module_id: ModuleId
    var root_package_decl: DeclId

    def __init__(
        out self,
        archive_idx: UInt16,
        var path: String,
        var header: MPKGHeader,
        var mlir_bytes: List[UInt8],
        backed_by_file: Bool = False,
    ) raises:
        self.archive_idx = archive_idx
        var backing_path = path.copy() if backed_by_file else String("")
        var expected_uncomp = (
            header.uncompressed_size if backed_by_file else UInt64(0)
        )
        self.path = path^
        self.header = header^
        self.bc = MLIRBytecodeFile(mlir_bytes^, backing_path^, expected_uncomp)
        self.cache = DialectDecoderCache(
            self.bc, self.header.mojo_version, self.header.mlir_checksum
        )
        self.root_module_id = ModuleId.INVALID
        self.root_package_decl = DeclId.INVALID

    def is_evicted(self) -> Bool __accesses(imm self.bc):
        return self.bc.is_evicted()

    def evict_raw_buffer(mut self):
        self.bc.evict_raw_buffer()

    def ensure_raw_loaded(mut self) raises:
        self.bc.ensure_raw_loaded()

    @staticmethod
    def load(
        archive_idx: UInt16,
        path: String,
        expected_mojo_version: MojoVersion,
        expected_mlir_checksum: String,
        ignore_incompatible_errors: Bool = False,
    ) raises -> Self:
        var loaded = load_mpkg_mlir_buffer(
            path,
            expected_mojo_version,
            expected_mlir_checksum,
            ignore_incompatible_errors,
        )
        var (hdr, buf) = loaded^
        return Self(archive_idx, String(path), hdr^, buf^, backed_by_file=True)


@fieldwise_init
struct MojocMountedPackage(Copyable, Movable):
    """Metadata produced when mounting a .mojoc archive into a ModuleId."""

    var archive_idx: UInt16
    var module_id: ModuleId
    var root_decl: DeclId
    var init_scope: ScopeId
    var nested_decls: List[DeclId]
    var package_name_sym: UInt32
    var namespace_path: List[UInt32]
    var dependencies: List[List[UInt32]]


struct _MaterializerResolver[
    pkg_o: ImmOrigin,
    sym_o: ImmOrigin,
    decls_o: ImmOrigin,
    scopes_o: ImmOrigin,
    param_o: ImmOrigin,
](MojocSymbolResolver, Movable):
    """Symbol resolver bridging dialects.mojo symbol refs into container tables.
    """

    var root_package_map: Pointer[Dict[UInt32, DeclId], Self.pkg_o]
    var ml_sym_table: Pointer[Dict[Tuple[DeclId, UInt32], DeclId], Self.sym_o]
    var decls: Pointer[DeclArena, Self.decls_o]
    var scopes: Pointer[ScopeArena, Self.scopes_o]
    var param_decl_map: Pointer[Dict[UInt32, DeclId], Self.param_o]

    def __init__(
        out self,
        root_package_map: Pointer[Dict[UInt32, DeclId], Self.pkg_o],
        ml_sym_table: Pointer[Dict[Tuple[DeclId, UInt32], DeclId], Self.sym_o],
        decls: Pointer[DeclArena, Self.decls_o],
        scopes: Pointer[ScopeArena, Self.scopes_o],
        param_decl_map: Pointer[Dict[UInt32, DeclId], Self.param_o],
    ) __accesses(
        none Self.pkg_o,
        none Self.sym_o,
        none Self.decls_o,
        none Self.scopes_o,
        none Self.param_o,
    ):
        self.root_package_map = root_package_map
        self.ml_sym_table = ml_sym_table
        self.decls = decls
        self.scopes = scopes
        self.param_decl_map = param_decl_map

    def resolve_symbol_ref(mut self, parts: ImmSpan[UInt32, _]) -> DeclId:
        if len(parts) == 0:
            return DeclId.INVALID
        var cur: DeclId
        if case .some(root_d) = self.root_package_map[].find(parts[0]):
            cur = root_d
        elif case .some(top_d) = self.ml_sym_table[].find(
            (DeclId.INVALID, parts[0])
        ):
            cur = top_d
        else:
            return DeclId.INVALID
        for i in range(1, len(parts)):
            if case .some(next_d) = self.ml_sym_table[].find((cur, parts[i])):
                cur = next_d
            else:
                return DeclId.INVALID
        return cur

    def resolve_module_ref(mut self, parts: ImmSpan[UInt32, _]) -> ModuleId:
        _ = self.resolve_symbol_ref(parts)
        return ModuleId.INVALID

    def resolve_param_decl_ref(mut self, name_sym: UInt32) -> DeclId:
        if case .some(d) = self.param_decl_map[].find(name_sym):
            return d
        return DeclId.INVALID

    def resolve_trait_witness(
        mut self, trait_decl: DeclId, witness_sym: UInt32
    ) -> DeclId:
        if not trait_decl.is_valid():
            return DeclId.INVALID
        if case .some(d) = self.ml_sym_table[].find((trait_decl, witness_sym)):
            return d
        if self.decls[].has_signature(trait_decl):
            var members_scope = (
                self.decls[].get_signature(trait_decl).members_scope
            )
            if members_scope.is_valid():
                var found = self.scopes[].lookup_local(
                    members_scope, witness_sym
                )
                for i in range(len(found)):
                    var dk = self.decls[].get_entry(found[i]).kind
                    if dk == DeclKind.alias_decl or dk == DeclKind.var_decl:
                        return found[i]
                if len(found) > 0:
                    return found[0]
        return DeclId.INVALID

    def lookup_trait_signature_type(
        mut self, trait_decl: DeclId
    ) -> Optional[TypeId]:
        if trait_decl.is_valid() and self.decls[].has_signature(trait_decl):
            return self.decls[].get_signature(trait_decl).type_id
        return None

    def is_unresolved_trait_decl(self, trait_decl: DeclId) -> Bool:
        if not trait_decl.is_valid():
            return False
        if self.decls[].get_entry(trait_decl).kind != DeclKind.trait_decl:
            return False
        return not self.decls[].has_signature(trait_decl)


def _join_sym_path(
    interner: StringInterner, parts: ImmSpan[UInt32, _], sep: StaticString
) -> String:
    var out = String("")
    for i in range(len(parts)):
        if i > 0:
            out += sep
        out += interner.resolve(parts[i])
    return out^


struct MojocMaterializer(Movable):
    """Lazy signature-first / body-on-demand .mojoc DeclMaterializer backend."""

    var archives: List[MojocArchive]
    var mounted_packages: List[MojocMountedPackage]
    var decl_to_archive: Dict[DeclId, UInt16]
    var decl_op_kinds: Dict[DeclId, MojocOpKind]
    var package_by_root_sym: Dict[UInt32, DeclId]
    var container_ml_sym_table: Dict[Tuple[DeclId, UInt32], DeclId]
    var func_symbol_map: Dict[String, DeclId]
    var conversion_thunks: Dict[UInt32, DeclId]
    var closure_stubs: Dict[UInt32, DeclId]
    var closure_trait_decl: DeclId
    var extension_table: Dict[Tuple[DeclId, UInt32], List[DeclId]]
    var visited_attr_types: Dict[UInt64, Bool]
    var active_walk_keys: Dict[UInt64, Bool]
    var active_decls: List[DeclId]
    var container_param_scopes: Dict[DeclId, List[Tuple[UInt32, DeclId]]]

    def __init__(out self):
        self.archives = List[MojocArchive]()
        self.mounted_packages = List[MojocMountedPackage]()
        self.decl_to_archive = Dict[DeclId, UInt16]()
        self.decl_op_kinds = Dict[DeclId, MojocOpKind]()
        self.package_by_root_sym = Dict[UInt32, DeclId]()
        self.container_ml_sym_table = Dict[Tuple[DeclId, UInt32], DeclId]()
        self.func_symbol_map = Dict[String, DeclId]()
        self.conversion_thunks = Dict[UInt32, DeclId]()
        self.closure_stubs = Dict[UInt32, DeclId]()
        self.closure_trait_decl = DeclId.INVALID
        self.extension_table = Dict[Tuple[DeclId, UInt32], List[DeclId]]()
        self.visited_attr_types = Dict[UInt64, Bool]()
        self.active_walk_keys = Dict[UInt64, Bool]()
        self.active_decls = List[DeclId]()
        self.container_param_scopes = Dict[
            DeclId, List[Tuple[UInt32, DeclId]]
        ]()

    def decl_op_kind(self, decl_id: DeclId) -> MojocOpKind:
        if case .some(k) = self.decl_op_kinds.find(decl_id):
            return k
        return MojocOpKind.unknown

    def extract_index(deinit self) -> Tuple[List[MojocArchive], MojocIndex]:
        """Consume `MojocMaterializer`, dropping transient walk scratch and
        returning `(archives, MojocIndex)` for immutable `WorkspaceBase`."""
        var idx = MojocIndex()
        idx.mounted_packages = self.mounted_packages^
        idx.decl_to_archive = self.decl_to_archive^
        idx.decl_op_kinds = self.decl_op_kinds^
        idx.package_by_root_sym = self.package_by_root_sym^
        idx.container_ml_sym_table = self.container_ml_sym_table^
        idx.func_symbol_map = self.func_symbol_map^
        idx.conversion_thunks = self.conversion_thunks^
        idx.closure_stubs = self.closure_stubs^
        idx.closure_trait_decl = self.closure_trait_decl
        idx.extension_table = self.extension_table^
        idx.container_param_scopes = self.container_param_scopes^
        return (self.archives^, idx^)

    def decl_op_name(self, decl_id: DeclId) -> String:
        return op_name_str(self.decl_op_kind(decl_id))

    def evict_archive_raw_buffer(mut self, archive_idx: UInt16):
        if Int(archive_idx) < len(self.archives):
            self.archives[Int(archive_idx)].evict_raw_buffer()

    def evict_all_raw_buffers(mut self):
        for i in range(len(self.archives)):
            self.archives[i].evict_raw_buffer()

    def load_archive(
        mut self,
        path: String,
        expected_mojo_version: MojoVersion,
        expected_mlir_checksum: String,
        ignore_incompatible_errors: Bool = False,
    ) raises -> UInt16:
        var idx = UInt16(len(self.archives))
        var archive = MojocArchive.load(
            idx,
            path,
            expected_mojo_version,
            expected_mlir_checksum,
            ignore_incompatible_errors,
        )
        self.archives.append(archive^)
        return idx

    def _is_active(self, decl_id: DeclId) -> Bool:
        for i in range(len(self.active_decls)):
            if self.active_decls[i] == decl_id:
                return True
        return False

    def _pop_active(mut self, decl_id: DeclId):
        if (
            len(self.active_decls) > 0
            and self.active_decls[len(self.active_decls) - 1] == decl_id
        ):
            _ = self.active_decls.pop()

    def lookup_ml_symbol(
        self, container: DeclId, mlir_sym_name_sym: UInt32
    ) -> Optional[DeclId]:
        return self.container_ml_sym_table.find((container, mlir_sym_name_sym))

    def lookup_symbol_path(
        mut self,
        parts: ImmSpan[UInt32, _],
        mut arenas: MojocArenas,
    ) raises -> Optional[DeclId]:
        """Resolve an MLIR symbol path lazily by materializing intermediate containers.
        """
        if len(parts) == 0:
            return None
        var cur: DeclId
        if case .some(root_d) = self.package_by_root_sym.find(parts[0]):
            cur = root_d
        elif case .some(top_d) = self.container_ml_sym_table.find(
            (DeclId.INVALID, parts[0])
        ):
            cur = top_d
        else:
            return None

        for i in range(1, len(parts)):
            self.materialize_mojoc_body(cur, arenas)
            if case .some(next_d) = self.container_ml_sym_table.find(
                (cur, parts[i])
            ):
                cur = next_d
            else:
                return None
        return cur

    def lookup_user_symbol_path(
        mut self,
        pkg_name: String,
        sub_path: List[String],
        mut arenas: MojocArenas,
    ) raises -> Optional[DeclId]:
        """Resolve a user-facing dotted path via ScopeArena lazily."""
        var pkg_sym = arenas.interner.intern(pkg_name)
        var cur_opt = self.package_by_root_sym.find(pkg_sym)
        if not cur_opt:
            return None
        var cur = cur_opt.value()
        for i in range(len(sub_path)):
            self.materialize_mojoc_body(cur, arenas)
            var scope = arenas.decls.get_signature(cur).members_scope
            if not scope.is_valid():
                return None
            var comp_sym = arenas.interner.intern(sub_path[i])
            var found = arenas.scopes.lookup_local(scope, comp_sym)
            if len(found) == 0:
                return None
            cur = found[0]
        self.resolve_mojoc_signature(cur, arenas)
        return cur

    def _build_param_decl_map(
        self,
        container_decl: DeclId,
        parent_decl: DeclId = DeclId.INVALID,
    ) -> Dict[UInt32, DeclId]:
        var pmap = Dict[UInt32, DeclId]()
        if parent_decl.is_valid():
            if case .some(p_plist) = self.container_param_scopes.find(
                parent_decl
            ):
                for i in range(len(p_plist)):
                    pmap[p_plist[i][0]] = p_plist[i][1]
        if container_decl.is_valid():
            if case .some(plist) = self.container_param_scopes.find(
                container_decl
            ):
                for i in range(len(plist)):
                    pmap[plist[i][0]] = plist[i][1]
        return pmap^

    def _make_resolver(
        self,
        arenas: MojocArenas,
        pmap: Dict[UInt32, DeclId],
    ) -> _MaterializerResolver[
        origin_of(self.package_by_root_sym),
        origin_of(self.container_ml_sym_table),
        origin_of(arenas.decls),
        origin_of(arenas.scopes),
        origin_of(pmap),
    ] __accesses(
        imm self.package_by_root_sym,
        imm self.container_ml_sym_table,
        imm arenas.decls,
        imm arenas.scopes,
    ):
        return _MaterializerResolver(
            Pointer(to=self.package_by_root_sym),
            Pointer(to=self.container_ml_sym_table),
            Pointer(to=arenas.decls),
            Pointer(to=arenas.scopes),
            Pointer(to=pmap),
        )

    def _ensure_symbol_path_signatures(
        mut self,
        parts: ImmSpan[UInt32, _],
        mut arenas: MojocArenas,
    ) raises -> Tuple[DeclId, Bool]:
        if len(parts) == 0:
            return (DeclId.INVALID, False)
        var cur: DeclId
        if case .some(root_d) = self.package_by_root_sym.find(parts[0]):
            cur = root_d
        elif case .some(top_d) = self.container_ml_sym_table.find(
            (DeclId.INVALID, parts[0])
        ):
            cur = top_d
        else:
            return (DeclId.INVALID, True)

        for i in range(1, len(parts)):
            if not arenas.decls.get_entry(cur).resolvedness.at_least(
                DeclResolvedness.body
            ):
                self.materialize_mojoc_body(cur, arenas)
            if case .some(next_d) = self.container_ml_sym_table.find(
                (cur, parts[i])
            ):
                cur = next_d
            else:
                return (DeclId.INVALID, True)
        return (cur, False)

    def _collect_built_package_chain(
        mut self,
        archive_idx: UInt16,
        pkg_op_hdr: ParsedOpHeader,
        mut arenas: MojocArenas,
    ) raises -> List[UInt32]:
        var chain = List[UInt32]()
        var cur_hdr = pkg_op_hdr.copy()
        while True:
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(
                cur_hdr.prop_idx
            )
            var props = LitPackageProps.read(pc)
            var sym_id = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(props.sym_name),
                arenas.interner,
            )
            chain.append(sym_id)
            var is_ns = False
            if props.is_namespace >= 0:
                is_ns = self.archives[Int(archive_idx)].cache.get_bool_attr(
                    self.archives[Int(archive_idx)].bc,
                    Int(props.is_namespace),
                    arenas.interner,
                )
            if not is_ns or not cur_hdr.is_isolated_from_above:
                break
            var rc = self.archives[Int(archive_idx)].bc.cursor_at(
                cur_hdr.region_payload_start,
                cur_hdr.region_payload_start + cur_hdr.region_payload_len,
            )
            var reg = MLIRBytecodeFile.read_region_header(rc)
            if reg.num_blocks == 0:
                break
            var blk = MLIRBytecodeFile.read_block_header(rc)
            if blk.num_ops == 0:
                break
            var found_child = False
            for _ in range(blk.num_ops):
                var ch = self.archives[Int(archive_idx)].bc.read_op_header(rc)
                if (
                    self.archives[Int(archive_idx)].bc.op_kind(ch)
                    == MojocOpKind.lit_package
                ):
                    cur_hdr = ch^
                    found_child = True
                    break
                self.archives[Int(archive_idx)].bc.skip_op_regions(rc, ch)
            if not found_child:
                break
        return chain^

    def validate_and_mount_package(
        mut self,
        archive_idx: UInt16,
        mount_namespace: ImmSpan[UInt32, _],
        expected_pkg_name_sym: UInt32,
        module_id: ModuleId,
        mut arenas: MojocArenas,
    ) raises -> MojocMountedPackage:
        """Validate PackageOp(isNamespace=True) chain, mount package, and dedup top-level stubs.
        """
        self.archives[Int(archive_idx)].ensure_raw_loaded()
        var root_ir = self.archives[Int(archive_idx)].bc.root_ir_cursor()
        var root_blk = MLIRBytecodeFile.read_block_header(root_ir)
        if root_blk.num_ops < 1:
            raise Error("invalid .mojoc archive: missing top-level module op")
        var mod_op = self.archives[Int(archive_idx)].bc.read_op_header(root_ir)
        if (
            self.archives[Int(archive_idx)].bc.op_kind(mod_op)
            != MojocOpKind.builtin_module
            or not mod_op.is_isolated_from_above
        ):
            raise Error(
                "invalid .mojoc archive: expected isolated builtin.module"
            )

        var mod_cursor = self.archives[Int(archive_idx)].bc.cursor_at(
            mod_op.region_payload_start,
            mod_op.region_payload_start + mod_op.region_payload_len,
        )
        var mod_reg = MLIRBytecodeFile.read_region_header(mod_cursor)
        if mod_reg.num_blocks == 0:
            raise Error("invalid .mojoc archive: empty builtin.module region")
        var mod_blk = MLIRBytecodeFile.read_block_header(mod_cursor)

        var pkg_ops = List[ParsedOpHeader]()
        var sibling_ops = List[ParsedOpHeader]()
        for _ in range(mod_blk.num_ops):
            var op_hdr = self.archives[Int(archive_idx)].bc.read_op_header(
                mod_cursor
            )
            var op_k = self.archives[Int(archive_idx)].bc.op_kind(op_hdr)
            if op_k == MojocOpKind.lit_package:
                pkg_ops.append(op_hdr.copy())
            else:
                sibling_ops.append(op_hdr.copy())
            self.archives[Int(archive_idx)].bc.skip_op_regions(
                mod_cursor, op_hdr
            )

        if len(pkg_ops) == 0:
            raise Error("invalid .mojoc archive: no lit.package found")

        var root_pkg_op = pkg_ops[0].copy()
        var cur_pkg_op = root_pkg_op.copy()
        var built_chain = self._collect_built_package_chain(
            archive_idx, root_pkg_op, arenas
        )
        var built_path_str = _join_sym_path(
            arenas.interner, ImmSpan(built_chain), "."
        )
        var mount_parts = List[UInt32]()
        for i in range(len(mount_namespace)):
            mount_parts.append(mount_namespace[i])
        if expected_pkg_name_sym != 0:
            mount_parts.append(expected_pkg_name_sym)
        var mount_path_str = _join_sym_path(
            arenas.interner, ImmSpan(mount_parts), "."
        )
        var pkg_path = self.archives[Int(archive_idx)].path.copy()

        # Walk expected mount_namespace wrappers
        for ns_i in range(len(mount_namespace)):
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(
                cur_pkg_op.prop_idx
            )
            var props = LitPackageProps.read(pc)
            var sym = self.archives[Int(archive_idx)].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(props.sym_name),
                arenas.interner,
            )
            var is_ns = False
            if props.is_namespace >= 0:
                is_ns = self.archives[Int(archive_idx)].cache.get_bool_attr(
                    self.archives[Int(archive_idx)].bc,
                    Int(props.is_namespace),
                    arenas.interner,
                )
            if not is_ns or sym != mount_namespace[ns_i]:
                if (
                    expected_pkg_name_sym != 0
                    and len(built_chain) == 1
                    and built_chain[0] == expected_pkg_name_sym
                ):
                    raise Error(
                        t"precompiled package '{pkg_path}' must be imported"
                        t" directly from an import root, not as"
                        t" '{mount_path_str}'"
                    )
                raise Error(
                    t"precompiled package '{pkg_path}' was built to be imported"
                    t" as '{built_path_str}', not as '{mount_path_str}'"
                )

            if not cur_pkg_op.is_isolated_from_above:
                raise Error(
                    t"precompiled package '{pkg_path}' was built to be imported"
                    t" as '{built_path_str}', not as '{mount_path_str}'"
                )
            var rc = self.archives[Int(archive_idx)].bc.cursor_at(
                cur_pkg_op.region_payload_start,
                cur_pkg_op.region_payload_start + cur_pkg_op.region_payload_len,
            )
            var _reg = MLIRBytecodeFile.read_region_header(rc)
            var blk = MLIRBytecodeFile.read_block_header(rc)
            var next_pkg: Optional[ParsedOpHeader] = None
            for _ in range(blk.num_ops):
                var ch = self.archives[Int(archive_idx)].bc.read_op_header(rc)
                if (
                    self.archives[Int(archive_idx)].bc.op_kind(ch)
                    == MojocOpKind.lit_package
                ):
                    next_pkg = ch.copy()
                self.archives[Int(archive_idx)].bc.skip_op_regions(rc, ch)
            if not next_pkg:
                raise Error(
                    t"precompiled package '{pkg_path}' was built to be imported"
                    t" as '{built_path_str}', not as '{mount_path_str}'"
                )
            cur_pkg_op = next_pkg.value().copy()

        # Validate unwrapped leaf lit.package
        var leaf_pc = self.archives[Int(archive_idx)].bc.prop_cursor(
            cur_pkg_op.prop_idx
        )
        var leaf_props = LitPackageProps.read(leaf_pc)
        var leaf_sym = self.archives[
            Int(archive_idx)
        ].cache.get_string_attr_sym(
            self.archives[Int(archive_idx)].bc,
            Int(leaf_props.sym_name),
            arenas.interner,
        )
        var leaf_is_ns = False
        if leaf_props.is_namespace >= 0:
            leaf_is_ns = self.archives[Int(archive_idx)].cache.get_bool_attr(
                self.archives[Int(archive_idx)].bc,
                Int(leaf_props.is_namespace),
                arenas.interner,
            )
        if leaf_is_ns or (
            expected_pkg_name_sym != 0 and leaf_sym != expected_pkg_name_sym
        ):
            if (
                len(mount_namespace) > 0
                and built_chain[0] == expected_pkg_name_sym
            ):
                raise Error(
                    t"precompiled package '{pkg_path}' must be imported"
                    t" directly from an import root, not as '{mount_path_str}'"
                )
            raise Error(
                t"precompiled package '{pkg_path}' was built to be imported as"
                t" '{built_path_str}', not as '{mount_path_str}'"
            )

        var deps = List[List[UInt32]]()
        if leaf_props.dependencies >= 0:
            self.archives[Int(archive_idx)].cache.decode_attr(
                self.archives[Int(archive_idx)].bc,
                Int(leaf_props.dependencies),
                arenas.interner,
            )
            var dspan = (
                self.archives[Int(archive_idx)]
                .cache.attrs[Int(leaf_props.dependencies)]
                .child_attrs
            )
            for i in range(Int(dspan.count)):
                var ref_idx = Int(
                    self.archives[Int(archive_idx)].cache.u32_pool[
                        Int(dspan.start) + i
                    ]
                )
                deps.append(
                    self.archives[Int(archive_idx)].cache.get_symbol_ref_parts(
                        self.archives[Int(archive_idx)].bc,
                        ref_idx,
                        arenas.interner,
                    )
                )

        # Register mount_namespace root chain if mounted under namespace
        var top_scope = arenas.scopes.create_scope(ScopeKind.module_scope)
        var ns_parent_decl = DeclId.INVALID
        var ns_parent_scope = top_scope
        if len(mount_namespace) > 0:
            for ni in range(len(mount_namespace)):
                var ns_sym = mount_namespace[ni]
                var existing_ns = DeclId.INVALID
                if ni == 0:
                    if case .some(root_ns) = self.package_by_root_sym.find(
                        ns_sym
                    ):
                        existing_ns = root_ns
                else:
                    if case .some(child_ns) = self.container_ml_sym_table.find(
                        (ns_parent_decl, ns_sym)
                    ):
                        existing_ns = child_ns
                if existing_ns.is_valid():
                    ns_parent_decl = existing_ns
                    ns_parent_scope = arenas.decls.get_signature(
                        existing_ns
                    ).members_scope
                else:
                    var ns_members_scope = arenas.scopes.create_scope(
                        ScopeKind.package_scope, ns_parent_scope
                    )
                    var ns_decl = arenas.decls.alloc_decl(
                        DeclEntry(
                            DeclKind.package_decl,
                            DeclOriginSource.mojoc_bytecode,
                            DeclResolvedness.body,
                            ns_sym,
                            ns_parent_decl,
                            module_id,
                            ns_parent_scope,
                            FileSpan.INVALID,
                            False,
                            DiagId.INVALID,
                            DeclEntry.INVALID_ARENA_IDX,
                            DeclEntry.INVALID_ARENA_IDX,
                            0,
                        )
                    )
                    var ns_meta_tid = arenas.types.make_meta_type(
                        arenas.types.intern(TypeKind.module_type(module_id))
                    )
                    _ = arenas.decls.set_signature(
                        ns_decl,
                        DeclSignature(
                            ns_decl,
                            ns_meta_tid,
                            SliceSpan.EMPTY,
                            SliceSpan.EMPTY,
                            SliceSpan.EMPTY,
                            ns_members_scope,
                            True,
                            TypeConvention.memory_only,
                            0,
                            False,
                        ),
                    )
                    _ = arenas.decls.set_body(
                        ns_decl,
                        DeclBody(
                            ns_decl,
                            StmtId.INVALID,
                            ExprId.INVALID,
                            None,
                            SliceSpan.EMPTY,
                            SliceSpan.EMPTY,
                        ),
                    )
                    arenas.scopes.bind(ns_parent_scope, ns_sym, ns_decl)
                    if ni == 0:
                        self.package_by_root_sym[ns_sym] = ns_decl
                        self.container_ml_sym_table[
                            (DeclId.INVALID, ns_sym)
                        ] = ns_decl
                    else:
                        self.container_ml_sym_table[
                            (ns_parent_decl, ns_sym)
                        ] = ns_decl
                    ns_parent_decl = ns_decl
                    ns_parent_scope = ns_members_scope

        # Allocate root package DeclEntry
        var handle = BytecodeHandleCodec.encode(
            archive_idx,
            UInt32(cur_pkg_op.op_header_offset),
            UInt32(cur_pkg_op.region_section_offset),
        )
        var pkg_decl = arenas.decls.alloc_decl(
            DeclEntry(
                DeclKind.package_decl,
                DeclOriginSource.mojoc_bytecode,
                DeclResolvedness.unparsed,
                leaf_sym,
                ns_parent_decl,
                module_id,
                ns_parent_scope,
                FileSpan.INVALID,
                False,
                DiagId.INVALID,
                DeclEntry.INVALID_ARENA_IDX,
                DeclEntry.INVALID_ARENA_IDX,
                handle,
            )
        )
        self.decl_to_archive[pkg_decl] = archive_idx
        self.decl_op_kinds[pkg_decl] = MojocOpKind.lit_package
        self.archives[Int(archive_idx)].root_module_id = module_id
        self.archives[Int(archive_idx)].root_package_decl = pkg_decl
        if len(mount_namespace) > 0:
            self.container_ml_sym_table[(ns_parent_decl, leaf_sym)] = pkg_decl
        else:
            self.package_by_root_sym[leaf_sym] = pkg_decl
            self.container_ml_sym_table[(DeclId.INVALID, leaf_sym)] = pkg_decl
            if (
                leaf_sym == StringInterner.SYM_STD
                or leaf_sym == StringInterner.SYM_BUILTIN
            ):
                arenas.std_symbols.mounted = True
        arenas.scopes.bind(ns_parent_scope, leaf_sym, pkg_decl)

        # Deduplicate top-level siblings (conversion thunks, closure stubs, closure trait)
        for s_i in range(len(sibling_ops)):
            var sop = sibling_ops[s_i].copy()
            var skind = self.archives[Int(archive_idx)].bc.op_kind(sop)
            var shandle = BytecodeHandleCodec.encode(
                archive_idx,
                UInt32(sop.op_header_offset),
                UInt32(sop.region_section_offset),
            )
            if skind == MojocOpKind.lit_fn:
                var pc = self.archives[Int(archive_idx)].bc.prop_cursor(
                    sop.prop_idx
                )
                var fprops = LitFnProps.read(pc)
                if fprops.thunk_key >= 0:
                    var tk_sym = self.archives[
                        Int(archive_idx)
                    ].cache.get_any_attr_key(
                        self.archives[Int(archive_idx)].bc,
                        Int(fprops.thunk_key),
                        arenas.interner,
                    )
                    if tk_sym in self.conversion_thunks:
                        continue
                    var fn_sym = tk_sym
                    if fprops.sym_name >= 0:
                        fn_sym = self.archives[
                            Int(archive_idx)
                        ].cache.get_string_attr_sym(
                            self.archives[Int(archive_idx)].bc,
                            Int(fprops.sym_name),
                            arenas.interner,
                        )
                    var d = arenas.decls.alloc_decl(
                        DeclEntry(
                            DeclKind.fn_decl,
                            DeclOriginSource.mojoc_bytecode,
                            DeclResolvedness.unparsed,
                            fn_sym,
                            DeclId.INVALID,
                            module_id,
                            top_scope,
                            FileSpan.INVALID,
                            False,
                            DiagId.INVALID,
                            DeclEntry.INVALID_ARENA_IDX,
                            DeclEntry.INVALID_ARENA_IDX,
                            shandle,
                        )
                    )
                    self.decl_to_archive[d] = archive_idx
                    self.decl_op_kinds[d] = MojocOpKind.lit_fn
                    self.conversion_thunks[tk_sym] = d
                    self.container_ml_sym_table[(DeclId.INVALID, fn_sym)] = d
            elif skind == MojocOpKind.lit_struct_decl:
                var pc = self.archives[Int(archive_idx)].bc.prop_cursor(
                    sop.prop_idx
                )
                var sprops = LitStructDeclProps.read(
                    pc, self.archives[Int(archive_idx)].cache.schema_profile
                )
                if sprops.closure_thunk_key >= 0:
                    var ck_sym = self.archives[
                        Int(archive_idx)
                    ].cache.get_any_attr_key(
                        self.archives[Int(archive_idx)].bc,
                        Int(sprops.closure_thunk_key),
                        arenas.interner,
                    )
                    if ck_sym in self.closure_stubs:
                        continue
                    var st_sym = self.archives[
                        Int(archive_idx)
                    ].cache.get_string_attr_sym(
                        self.archives[Int(archive_idx)].bc,
                        Int(sprops.sym_name),
                        arenas.interner,
                    )
                    var d = arenas.decls.alloc_decl(
                        DeclEntry(
                            DeclKind.struct_decl,
                            DeclOriginSource.mojoc_bytecode,
                            DeclResolvedness.unparsed,
                            st_sym,
                            DeclId.INVALID,
                            module_id,
                            top_scope,
                            FileSpan.INVALID,
                            False,
                            DiagId.INVALID,
                            DeclEntry.INVALID_ARENA_IDX,
                            DeclEntry.INVALID_ARENA_IDX,
                            shandle,
                        )
                    )
                    self.decl_to_archive[d] = archive_idx
                    self.decl_op_kinds[d] = MojocOpKind.lit_struct_decl
                    self.closure_stubs[ck_sym] = d
                    self.container_ml_sym_table[(DeclId.INVALID, st_sym)] = d
            elif skind == MojocOpKind.lit_trait_decl:
                var pc = self.archives[Int(archive_idx)].bc.prop_cursor(
                    sop.prop_idx
                )
                var tprops = LitTraitDeclProps.read(pc)
                var tr_sym = self.archives[
                    Int(archive_idx)
                ].cache.get_string_attr_sym(
                    self.archives[Int(archive_idx)].bc,
                    Int(tprops.sym_name),
                    arenas.interner,
                )
                var tr_name = arenas.interner.resolve_ref(tr_sym)
                if (
                    tr_name == "##__mojo_closure__##"
                    or tr_name == "##__mojo_closure_imm__##"
                    or tr_name == "##__mojo_closure_mut__##"
                    or tr_name == "##__mojo_closure_deinit__##"
                ):
                    if (DeclId.INVALID, tr_sym) in self.container_ml_sym_table:
                        continue
                    var d = arenas.decls.alloc_decl(
                        DeclEntry(
                            DeclKind.trait_decl,
                            DeclOriginSource.mojoc_bytecode,
                            DeclResolvedness.unparsed,
                            tr_sym,
                            DeclId.INVALID,
                            module_id,
                            top_scope,
                            FileSpan.INVALID,
                            False,
                            DiagId.INVALID,
                            DeclEntry.INVALID_ARENA_IDX,
                            DeclEntry.INVALID_ARENA_IDX,
                            shandle,
                        )
                    )
                    self.decl_to_archive[d] = archive_idx
                    self.decl_op_kinds[d] = MojocOpKind.lit_trait_decl
                    if (
                        not self.closure_trait_decl.is_valid()
                        or tr_name == "##__mojo_closure_mut__##"
                    ):
                        self.closure_trait_decl = d
                    self.container_ml_sym_table[(DeclId.INVALID, tr_sym)] = d

        self.resolve_mojoc_signature(pkg_decl, arenas)
        var ns_copy = List[UInt32]()
        for i in range(len(mount_namespace)):
            ns_copy.append(mount_namespace[i])
        var mounted = MojocMountedPackage(
            archive_idx,
            module_id,
            pkg_decl,
            ScopeId.INVALID,
            List[DeclId](),
            leaf_sym,
            ns_copy^,
            deps^,
        )
        self.mounted_packages.append(mounted.copy())
        return mounted^

    def walk_attr_refs(
        mut self,
        archive_idx: UInt16,
        attr_idx: Int,
        signatures_only: Bool,
        mut arenas: MojocArenas,
    ) raises -> Bool:
        """BytecodeRefWalker enforcing the failure-caching invariant (02 §3.4).
        """
        if attr_idx < 0:
            return True
        var key = (
            (UInt64(archive_idx) << 40)
            | (UInt64(1 if signatures_only else 0) << 38)
            | UInt64(attr_idx)
        )
        if case .some(ok) = self.visited_attr_types.find(key):
            if ok:
                return True
        if key in self.active_walk_keys:
            return True
        self.active_walk_keys[key] = True
        self.archives[Int(archive_idx)].ensure_raw_loaded()

        self.archives[Int(archive_idx)].cache.decode_attr(
            self.archives[Int(archive_idx)].bc, attr_idx, arenas.interner
        )
        var rec = self.archives[Int(archive_idx)].cache.attrs[attr_idx].copy()
        var interrupted = False
        try:
            if rec.dialect_code == DIALECT_KGEN and (
                rec.tag == 19
                or rec.tag == 16
                or rec.tag == 17
                or rec.tag == 27
                or rec.tag == 41
                or rec.tag == 76
            ):
                var sym_attr_idx = Int(rec.attr_idx0)
                if rec.tag == 27:
                    # GetWitnessAttr: traitSymbol is attr_idx1 (TraitSymbolAttr)
                    var ts_idx = Int(rec.attr_idx1)
                    if ts_idx >= 0:
                        self.archives[Int(archive_idx)].cache.decode_attr(
                            self.archives[Int(archive_idx)].bc,
                            ts_idx,
                            arenas.interner,
                        )
                        sym_attr_idx = Int(
                            self.archives[Int(archive_idx)]
                            .cache.attrs[ts_idx]
                            .attr_idx0
                        )
                if sym_attr_idx >= 0:
                    var parts = self.archives[
                        Int(archive_idx)
                    ].cache.get_symbol_ref_parts(
                        self.archives[Int(archive_idx)].bc,
                        sym_attr_idx,
                        arenas.interner,
                    )
                    var res = self._ensure_symbol_path_signatures(
                        ImmSpan(parts), arenas
                    )
                    if res[1]:
                        interrupted = True
                    elif res[0].is_valid():
                        self.resolve_mojoc_signature(res[0], arenas)
                        if rec.tag == 27 and not self._is_active(res[0]):
                            self.materialize_mojoc_body(res[0], arenas)
                        elif rec.tag == 19 and not signatures_only:
                            var dk = arenas.decls.get_entry(res[0]).kind
                            if dk == DeclKind.fn_decl:
                                self.materialize_mojoc_body(res[0], arenas)
            elif rec.dialect_code == DIALECT_LIT and rec.tag == 1:
                var parts = self.archives[
                    Int(archive_idx)
                ].cache.get_symbol_ref_parts(
                    self.archives[Int(archive_idx)].bc,
                    Int(rec.attr_idx0),
                    arenas.interner,
                )
                var res = self._ensure_symbol_path_signatures(
                    ImmSpan(parts), arenas
                )
                if res[1]:
                    interrupted = True
                elif res[0].is_valid():
                    self.resolve_mojoc_signature(res[0], arenas)
            elif rec.dialect_code == DIALECT_BUILTIN and (
                rec.tag == 4 or rec.tag == 5
            ):
                var parts = self.archives[
                    Int(archive_idx)
                ].cache.get_symbol_ref_parts(
                    self.archives[Int(archive_idx)].bc,
                    attr_idx,
                    arenas.interner,
                )
                var res = self._ensure_symbol_path_signatures(
                    ImmSpan(parts), arenas
                )
                if res[1]:
                    interrupted = True
                elif res[0].is_valid():
                    self.resolve_mojoc_signature(res[0], arenas)

            if rec.dialect_code == DIALECT_KGEN and rec.tag == 71:
                for i in range(Int(rec.extra_u32.count)):
                    var c_idx = Int(
                        self.archives[Int(archive_idx)].cache.u32_pool[
                            Int(rec.extra_u32.start) + i
                        ]
                    )
                    if not self.walk_attr_refs(
                        archive_idx, c_idx, signatures_only, arenas
                    ):
                        interrupted = True

            if rec.type_idx >= 0:
                if not self.walk_type_refs(
                    archive_idx, Int(rec.type_idx), signatures_only, arenas
                ):
                    interrupted = True
            if rec.attr_idx0 >= 0 and not (
                rec.dialect_code == DIALECT_BUILTIN
                and (rec.tag == 4 or rec.tag == 5)
            ):
                if not self.walk_attr_refs(
                    archive_idx, Int(rec.attr_idx0), signatures_only, arenas
                ):
                    interrupted = True
            if rec.attr_idx1 >= 0:
                if not self.walk_attr_refs(
                    archive_idx, Int(rec.attr_idx1), signatures_only, arenas
                ):
                    interrupted = True
            if rec.attr_idx2 >= 0:
                if not self.walk_attr_refs(
                    archive_idx, Int(rec.attr_idx2), signatures_only, arenas
                ):
                    interrupted = True

            if not (rec.dialect_code == DIALECT_BUILTIN and rec.tag == 5):
                for i in range(Int(rec.child_attrs.count)):
                    var sub_idx = Int(
                        self.archives[Int(archive_idx)].cache.u32_pool[
                            Int(rec.child_attrs.start) + i
                        ]
                    )
                    if not self.walk_attr_refs(
                        archive_idx, sub_idx, signatures_only, arenas
                    ):
                        interrupted = True

            for i in range(Int(rec.child_types.count)):
                var sub_t = Int(
                    self.archives[Int(archive_idx)].cache.u32_pool[
                        Int(rec.child_types.start) + i
                    ]
                )
                if not self.walk_type_refs(
                    archive_idx, sub_t, signatures_only, arenas
                ):
                    interrupted = True
        finally:
            try:
                _ = self.active_walk_keys.pop(key)
            except:
                pass

        if not interrupted:
            self.visited_attr_types[key] = True
            return True
        return False

    def walk_type_refs(
        mut self,
        archive_idx: UInt16,
        type_idx: Int,
        signatures_only: Bool,
        mut arenas: MojocArenas,
    ) raises -> Bool:
        if type_idx < 0:
            return True
        var key = (
            (UInt64(archive_idx) << 40)
            | (UInt64(1) << 39)
            | (UInt64(1 if signatures_only else 0) << 38)
            | UInt64(type_idx)
        )
        if case .some(ok) = self.visited_attr_types.find(key):
            if ok:
                return True
        if key in self.active_walk_keys:
            return True
        self.active_walk_keys[key] = True
        self.archives[Int(archive_idx)].ensure_raw_loaded()

        self.archives[Int(archive_idx)].cache.decode_type(
            self.archives[Int(archive_idx)].bc, type_idx, arenas.interner
        )
        var rec = self.archives[Int(archive_idx)].cache.types[type_idx].copy()
        var interrupted = False
        try:
            if rec.dialect_code == DIALECT_LIT and rec.tag == 4:
                var parts = self.archives[
                    Int(archive_idx)
                ].cache.get_symbol_ref_parts(
                    self.archives[Int(archive_idx)].bc,
                    Int(rec.attr_idx0),
                    arenas.interner,
                )
                var res = self._ensure_symbol_path_signatures(
                    ImmSpan(parts), arenas
                )
                if res[1]:
                    interrupted = True
                elif res[0].is_valid():
                    self.resolve_mojoc_signature(res[0], arenas)
            elif rec.dialect_code == DIALECT_KGEN and rec.tag == 15:
                var name_sym = self.archives[
                    Int(archive_idx)
                ].cache.get_string_attr_sym(
                    self.archives[Int(archive_idx)].bc,
                    Int(rec.attr_idx0),
                    arenas.interner,
                )
                var parts = resolve_kgen_struct_instance_name(
                    arenas.interner.resolve(name_sym), arenas.interner
                )
                if len(parts) > 0:
                    var res = self._ensure_symbol_path_signatures(
                        ImmSpan(parts), arenas
                    )
                    if res[1]:
                        interrupted = True
                    elif res[0].is_valid():
                        self.resolve_mojoc_signature(res[0], arenas)
            elif rec.dialect_code == DIALECT_BUILTIN and rec.tag == 2:
                for i in range(Int(rec.extra_u32.count)):
                    var res_t = Int(
                        self.archives[Int(archive_idx)].cache.u32_pool[
                            Int(rec.extra_u32.start) + i
                        ]
                    )
                    if not self.walk_type_refs(
                        archive_idx, res_t, signatures_only, arenas
                    ):
                        interrupted = True
            elif rec.dialect_code == DIALECT_LIT and rec.tag == 5:
                for i in range(Int(rec.extra_u32.count)):
                    var c_idx = Int(
                        self.archives[Int(archive_idx)].cache.u32_pool[
                            Int(rec.extra_u32.start) + i
                        ]
                    )
                    if not self.walk_attr_refs(
                        archive_idx, c_idx, signatures_only, arenas
                    ):
                        interrupted = True

            if rec.type_idx0 >= 0:
                if not self.walk_type_refs(
                    archive_idx, Int(rec.type_idx0), signatures_only, arenas
                ):
                    interrupted = True
            if rec.attr_idx0 >= 0 and not (
                rec.dialect_code == DIALECT_LIT and rec.tag == 4
            ):
                if not self.walk_attr_refs(
                    archive_idx, Int(rec.attr_idx0), signatures_only, arenas
                ):
                    interrupted = True
            if rec.attr_idx1 >= 0:
                if not self.walk_attr_refs(
                    archive_idx, Int(rec.attr_idx1), signatures_only, arenas
                ):
                    interrupted = True
            if rec.attr_idx2 >= 0:
                if not self.walk_attr_refs(
                    archive_idx, Int(rec.attr_idx2), signatures_only, arenas
                ):
                    interrupted = True

            for i in range(Int(rec.child_types.count)):
                var sub_t = Int(
                    self.archives[Int(archive_idx)].cache.u32_pool[
                        Int(rec.child_types.start) + i
                    ]
                )
                if not self.walk_type_refs(
                    archive_idx, sub_t, signatures_only, arenas
                ):
                    interrupted = True
            for i in range(Int(rec.child_attrs.count)):
                var sub_a = Int(
                    self.archives[Int(archive_idx)].cache.u32_pool[
                        Int(rec.child_attrs.start) + i
                    ]
                )
                if not self.walk_attr_refs(
                    archive_idx, sub_a, signatures_only, arenas
                ):
                    interrupted = True
        finally:
            try:
                _ = self.active_walk_keys.pop(key)
            except:
                pass

        if not interrupted:
            self.visited_attr_types[key] = True
            return True
        return False

    def _decode_param_decls(
        mut self,
        archive_idx: UInt16,
        owner_decl: DeclId,
        members_scope: ScopeId,
        owner_module: ModuleId,
        params_attr_idx: Int,
        is_synthetic_owner: Bool,
        mut arenas: MojocArenas,
        parent_decl: DeclId = DeclId.INVALID,
    ) raises -> SliceSpan:
        if params_attr_idx < 0:
            return SliceSpan.EMPTY
        self.archives[Int(archive_idx)].cache.decode_attr(
            self.archives[Int(archive_idx)].bc,
            params_attr_idx,
            arenas.interner,
        )
        var arr_span = (
            self.archives[Int(archive_idx)]
            .cache.attrs[params_attr_idx]
            .child_attrs
        )
        var pdecls = List[DeclId](capacity=Int(arr_span.count))
        var param_pairs = List[Tuple[UInt32, DeclId]]()
        var pmap = self._build_param_decl_map(owner_decl, parent_decl)

        for i in range(Int(arr_span.count)):
            var p_idx = Int(
                self.archives[Int(archive_idx)].cache.u32_pool[
                    Int(arr_span.start) + i
                ]
            )
            self.archives[Int(archive_idx)].cache.decode_attr(
                self.archives[Int(archive_idx)].bc, p_idx, arenas.interner
            )
            var prec = self.archives[Int(archive_idx)].cache.attrs[p_idx].copy()
            if prec.dialect_code != DIALECT_KGEN or prec.tag != 2:
                continue
            var raw_sym = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(prec.attr_idx0),
                arenas.interner,
            )
            var demangled_str = demangle_parameter_name(
                arenas.interner.resolve_ref(raw_sym)
            )
            var demangled_sym = arenas.interner.intern(demangled_str)
            var resolver = self._make_resolver(arenas, pmap)
            var ptid = lower_type_to_type_id(
                self.archives[Int(archive_idx)].cache,
                self.archives[Int(archive_idx)].bc,
                Int(prec.type_idx),
                arenas.interner,
                arenas.types,
                arenas.param_exprs,
                arenas.origins,
                arenas.traits,
                arenas.constraints,
                resolver,
            )
            var pd = arenas.decls.alloc_decl(
                DeclEntry(
                    DeclKind.param_decl,
                    DeclOriginSource.mojoc_bytecode,
                    DeclResolvedness.signature,
                    demangled_sym if not is_synthetic_owner else raw_sym,
                    owner_decl,
                    owner_module,
                    members_scope,
                    FileSpan.INVALID,
                    False,
                    DiagId.INVALID,
                    DeclEntry.INVALID_ARENA_IDX,
                    DeclEntry.INVALID_ARENA_IDX,
                    0,
                )
            )
            _ = arenas.decls.set_signature(
                pd,
                DeclSignature(
                    pd,
                    ptid,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    ScopeId.INVALID,
                    True,
                    TypeConvention.memory_only,
                    0,
                    False,
                ),
            )
            if not is_synthetic_owner and members_scope.is_valid():
                arenas.scopes.bind(members_scope, demangled_sym, pd)
            pmap[raw_sym] = pd
            param_pairs.append((raw_sym, pd))
            pdecls.append(pd)

        self.container_param_scopes[owner_decl] = param_pairs^
        return arenas.decls.push_decl_ids(ImmSpan(pdecls))

    def _decode_trait_param_decls_and_intern_ref(
        mut self,
        archive_idx: UInt16,
        trait_decl: DeclId,
        members_scope: ScopeId,
        owner_module: ModuleId,
        params_attr_idx: Int,
        is_pub: Bool,
        convention: TypeConvention,
        linear_msg: UInt32,
        is_closure: Bool,
        imm_parents: ImmSpan[TraitRefId, _],
        canon_ancestors: ImmSpan[TraitRefId, _],
        mut arenas: MojocArenas,
    ) raises -> Tuple[SliceSpan, TraitRefId]:
        if params_attr_idx < 0:
            var tref = arenas.traits.intern_trait_ref(
                trait_decl,
                SliceSpan.EMPTY,
                imm_parents,
                canon_ancestors,
                is_closure,
            )
            var tr_tid = arenas.types.intern(TypeKind.trait_type(tref))
            var meta_tid = arenas.types.make_meta_type(tr_tid)
            _ = arenas.decls.set_signature(
                trait_decl,
                DeclSignature(
                    trait_decl,
                    meta_tid,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    members_scope,
                    is_pub,
                    convention,
                    linear_msg,
                    False,
                ),
            )
            return (SliceSpan.EMPTY, tref)

        self.archives[Int(archive_idx)].cache.decode_attr(
            self.archives[Int(archive_idx)].bc,
            params_attr_idx,
            arenas.interner,
        )
        var arr_span = (
            self.archives[Int(archive_idx)]
            .cache.attrs[params_attr_idx]
            .child_attrs
        )
        var total = Int(arr_span.count)
        var slot_is_param = List[Bool](capacity=total)
        var slot_is_self = List[Bool](capacity=total)
        var slot_raw_sym = List[UInt32](capacity=total)
        var slot_demangled_sym = List[UInt32](capacity=total)
        var slot_type_idx = List[Int](capacity=total)
        var slot_pds = List[DeclId](capacity=total)

        for i in range(total):
            slot_pds.append(DeclId.INVALID)
            var p_idx = Int(
                self.archives[Int(archive_idx)].cache.u32_pool[
                    Int(arr_span.start) + i
                ]
            )
            self.archives[Int(archive_idx)].cache.decode_attr(
                self.archives[Int(archive_idx)].bc, p_idx, arenas.interner
            )
            var prec = self.archives[Int(archive_idx)].cache.attrs[p_idx].copy()
            if prec.dialect_code != DIALECT_KGEN or prec.tag != 2:
                slot_is_param.append(False)
                slot_is_self.append(False)
                slot_raw_sym.append(0)
                slot_demangled_sym.append(0)
                slot_type_idx.append(-1)
                continue
            var raw_sym = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(prec.attr_idx0),
                arenas.interner,
            )
            var demangled_str = demangle_parameter_name(
                arenas.interner.resolve_ref(raw_sym)
            )
            var demangled_sym = arenas.interner.intern(demangled_str)
            slot_is_param.append(True)
            slot_is_self.append(
                demangled_sym == StringInterner.SYM_UNDERSCORE_SELF
            )
            slot_raw_sym.append(raw_sym)
            slot_demangled_sym.append(demangled_sym)
            slot_type_idx.append(Int(prec.type_idx))

        var param_pairs = List[Tuple[UInt32, DeclId]]()
        var pmap = self._build_param_decl_map(trait_decl)
        var t_pexprs = List[ParamExprId]()

        # Pass 1: decode non-_Self parameters (omitting implicit _Self from TraitRefKey)
        for i in range(total):
            if not slot_is_param[i] or slot_is_self[i]:
                continue
            var resolver = self._make_resolver(arenas, pmap)
            var ptid = lower_type_to_type_id(
                self.archives[Int(archive_idx)].cache,
                self.archives[Int(archive_idx)].bc,
                slot_type_idx[i],
                arenas.interner,
                arenas.types,
                arenas.param_exprs,
                arenas.origins,
                arenas.traits,
                arenas.constraints,
                resolver,
            )
            var pd = arenas.decls.alloc_decl(
                DeclEntry(
                    DeclKind.param_decl,
                    DeclOriginSource.mojoc_bytecode,
                    DeclResolvedness.signature,
                    slot_demangled_sym[i],
                    trait_decl,
                    owner_module,
                    members_scope,
                    FileSpan.INVALID,
                    False,
                    DiagId.INVALID,
                    DeclEntry.INVALID_ARENA_IDX,
                    DeclEntry.INVALID_ARENA_IDX,
                    0,
                )
            )
            _ = arenas.decls.set_signature(
                pd,
                DeclSignature(
                    pd,
                    ptid,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    ScopeId.INVALID,
                    True,
                    TypeConvention.memory_only,
                    0,
                    False,
                ),
            )
            if members_scope.is_valid():
                arenas.scopes.bind(members_scope, slot_demangled_sym[i], pd)
            pmap[slot_raw_sym[i]] = pd
            param_pairs.append((slot_raw_sym[i], pd))
            slot_pds[i] = pd
            t_pexprs.append(
                arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(pd, ptid)
                )
            )

        # Intern canonical TraitRefId & set preliminary DeclSignature BEFORE decoding _Self
        var tref = arenas.traits.intern_trait_ref(
            trait_decl,
            arenas.types.intern_param_slice(ImmSpan(t_pexprs)),
            imm_parents,
            canon_ancestors,
            is_closure,
        )
        var tr_tid = arenas.types.intern(TypeKind.trait_type(tref))
        var meta_tid = arenas.types.make_meta_type(tr_tid)
        _ = arenas.decls.set_signature(
            trait_decl,
            DeclSignature(
                trait_decl,
                meta_tid,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
                members_scope,
                is_pub,
                convention,
                linear_msg,
                False,
            ),
        )

        # Pass 2: decode _Self parameter(s) now that tref & DeclSignature are populated
        for i in range(total):
            if not slot_is_param[i] or not slot_is_self[i]:
                continue
            var resolver = self._make_resolver(arenas, pmap)
            var ptid = lower_type_to_type_id(
                self.archives[Int(archive_idx)].cache,
                self.archives[Int(archive_idx)].bc,
                slot_type_idx[i],
                arenas.interner,
                arenas.types,
                arenas.param_exprs,
                arenas.origins,
                arenas.traits,
                arenas.constraints,
                resolver,
            )
            var pd = arenas.decls.alloc_decl(
                DeclEntry(
                    DeclKind.param_decl,
                    DeclOriginSource.mojoc_bytecode,
                    DeclResolvedness.signature,
                    slot_demangled_sym[i],
                    trait_decl,
                    owner_module,
                    members_scope,
                    FileSpan.INVALID,
                    False,
                    DiagId.INVALID,
                    DeclEntry.INVALID_ARENA_IDX,
                    DeclEntry.INVALID_ARENA_IDX,
                    0,
                )
            )
            _ = arenas.decls.set_signature(
                pd,
                DeclSignature(
                    pd,
                    ptid,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    ScopeId.INVALID,
                    True,
                    TypeConvention.memory_only,
                    0,
                    False,
                ),
            )
            if members_scope.is_valid():
                arenas.scopes.bind(members_scope, slot_demangled_sym[i], pd)
            pmap[slot_raw_sym[i]] = pd
            param_pairs.append((slot_raw_sym[i], pd))
            slot_pds[i] = pd

        var pdecls = List[DeclId](capacity=total)
        for i in range(total):
            if slot_is_param[i] and slot_pds[i].is_valid():
                pdecls.append(slot_pds[i])

        self.container_param_scopes[trait_decl] = param_pairs^
        return (arenas.decls.push_decl_ids(ImmSpan(pdecls)), tref)

    def resolve_mojoc_signature(
        mut self, decl_id: DeclId, mut arenas: MojocArenas
    ) raises:
        """Stage 1 lazy signature resolution (unparsed -> signature; O(1) fn body skip).
        """
        if not decl_id.is_valid():
            return
        var entry = arenas.decls.get_entry(decl_id).copy()
        if entry.resolvedness.at_least(DeclResolvedness.signature):
            return
        if self._is_active(decl_id):
            return

        var arch_opt = self.decl_to_archive.find(decl_id)
        if not arch_opt:
            return
        var archive_idx = arch_opt.value()
        self.active_decls.append(decl_id)
        arenas.decls.set_resolvedness(decl_id, DeclResolvedness.signature)

        try:
            self.archives[Int(archive_idx)].ensure_raw_loaded()
            var op_off = BytecodeHandleCodec.op_offset(entry.bytecode_handle)
            var bc_len = self.archives[Int(archive_idx)].bc.raw_len()
            var cursor = self.archives[Int(archive_idx)].bc.cursor_at(
                op_off, bc_len
            )
            var op_hdr = self.archives[Int(archive_idx)].bc.read_op_header(
                cursor
            )
            var op_kind = self.archives[Int(archive_idx)].bc.op_kind(op_hdr)
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(
                op_hdr.prop_idx
            )

            if op_kind == MojocOpKind.lit_package:
                var props = LitPackageProps.read(pc)
                var is_pub = True
                if props.sym_visibility >= 0:
                    var vsym = self.archives[
                        Int(archive_idx)
                    ].cache.get_string_attr_sym(
                        self.archives[Int(archive_idx)].bc,
                        Int(props.sym_visibility),
                        arenas.interner,
                    )
                    is_pub = arenas.interner.resolve_ref(vsym) != "private"
                var members_scope = arenas.scopes.create_scope(
                    ScopeKind.package_scope, entry.scope, decl_id
                )
                var mod_tid = arenas.types.intern(
                    TypeKind.module_type(entry.owner_module)
                )
                _ = arenas.decls.set_signature(
                    decl_id,
                    DeclSignature(
                        decl_id,
                        mod_tid,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        members_scope,
                        is_pub,
                        TypeConvention.memory_only,
                        0,
                        False,
                    ),
                )

            elif op_kind == MojocOpKind.lit_file_module:
                var props = LitFileModuleProps.read(pc)
                var is_pub = True
                if props.sym_visibility >= 0:
                    var vsym = self.archives[
                        Int(archive_idx)
                    ].cache.get_string_attr_sym(
                        self.archives[Int(archive_idx)].bc,
                        Int(props.sym_visibility),
                        arenas.interner,
                    )
                    is_pub = arenas.interner.resolve_ref(vsym) != "private"
                var members_scope = arenas.scopes.create_scope(
                    ScopeKind.module_scope, entry.scope, decl_id
                )
                var mod_tid = arenas.types.intern(
                    TypeKind.module_type(entry.owner_module)
                )
                _ = arenas.decls.set_signature(
                    decl_id,
                    DeclSignature(
                        decl_id,
                        mod_tid,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        members_scope,
                        is_pub,
                        TypeConvention.memory_only,
                        0,
                        False,
                    ),
                )

            elif op_kind == MojocOpKind.lit_struct_decl:
                var props = LitStructDeclProps.read(
                    pc, self.archives[Int(archive_idx)].cache.schema_profile
                )
                var is_pub = True
                if props.sym_visibility >= 0:
                    var vsym = self.archives[
                        Int(archive_idx)
                    ].cache.get_string_attr_sym(
                        self.archives[Int(archive_idx)].bc,
                        Int(props.sym_visibility),
                        arenas.interner,
                    )
                    is_pub = arenas.interner.resolve_ref(vsym) != "private"
                var is_synth = False
                if props.synthetic >= 0:
                    is_synth = self.archives[
                        Int(archive_idx)
                    ].cache.get_bool_attr(
                        self.archives[Int(archive_idx)].bc,
                        Int(props.synthetic),
                        arenas.interner,
                    )
                var linear_msg = UInt32(0)
                if props.linear_type_error_msg >= 0:
                    linear_msg = self.archives[
                        Int(archive_idx)
                    ].cache.get_string_attr_sym(
                        self.archives[Int(archive_idx)].bc,
                        Int(props.linear_type_error_msg),
                        arenas.interner,
                    )
                var members_scope = arenas.scopes.create_scope(
                    ScopeKind.struct_scope, entry.scope, decl_id
                )
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.params), True, arenas
                )
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.signature), True, arenas
                )
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.canonical_trait), True, arenas
                )
                if props.nonmaterializable_target >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx,
                        Int(props.nonmaterializable_target),
                        True,
                        arenas,
                    )
                var pdecls = self._decode_param_decls(
                    archive_idx,
                    decl_id,
                    members_scope,
                    entry.owner_module,
                    Int(props.params),
                    is_synth,
                    arenas,
                )

                var pmap = self._build_param_decl_map(decl_id)
                var resolver = self._make_resolver(arenas, pmap)
                var sig_tid = lower_type_attr_to_type_id(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    Int(props.signature),
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                var where_list = extract_type_signature_constraints(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    Int(props.signature),
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                var conf_list = extract_trait_type_conformances(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    Int(props.canonical_trait),
                    -1,
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                var where_span = arenas.decls.push_constraints(
                    ImmSpan(where_list)
                )
                var conf_span = arenas.decls.push_conformance_specs(
                    ImmSpan(conf_list)
                )
                var pd_ids = arenas.decls.decl_ids_view(pdecls)
                var pexpr_ids = List[ParamExprId](capacity=len(pd_ids))
                for pi in range(len(pd_ids)):
                    var pd = pd_ids[pi]
                    var ptid = arenas.decls.get_signature(pd).type_id
                    pexpr_ids.append(
                        arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(pd, ptid)
                        )
                    )
                var st_tid = arenas.types.intern(
                    TypeKind.struct_type(
                        decl_id,
                        arenas.types.intern_param_slice(ImmSpan(pexpr_ids)),
                    )
                )
                var meta_tid = arenas.types.make_meta_type(st_tid)
                if sig_tid.is_valid() and Int(sig_tid.raw) < Int(
                    arenas.types.count()
                ):
                    if case .type_signature(t_pspan) = arenas.types.get(
                        sig_tid
                    ).kind:
                        arenas.decls.set_param_specs(decl_id, t_pspan)
                _ = arenas.decls.set_signature(
                    decl_id,
                    DeclSignature(
                        decl_id,
                        meta_tid,
                        pdecls,
                        where_span,
                        conf_span,
                        members_scope,
                        is_pub,
                        props.convention,
                        linear_msg,
                        False,
                    ),
                )

            elif op_kind == MojocOpKind.lit_trait_decl:
                var props = LitTraitDeclProps.read(pc)
                var is_pub = True
                if props.sym_visibility >= 0:
                    var vsym = self.archives[
                        Int(archive_idx)
                    ].cache.get_string_attr_sym(
                        self.archives[Int(archive_idx)].bc,
                        Int(props.sym_visibility),
                        arenas.interner,
                    )
                    is_pub = arenas.interner.resolve_ref(vsym) != "private"
                var linear_msg = UInt32(0)
                if props.linear_type_error_msg >= 0:
                    linear_msg = self.archives[
                        Int(archive_idx)
                    ].cache.get_string_attr_sym(
                        self.archives[Int(archive_idx)].bc,
                        Int(props.linear_type_error_msg),
                        arenas.interner,
                    )
                var members_scope = arenas.scopes.create_scope(
                    ScopeKind.trait_scope, entry.scope, decl_id
                )
                var tr_e_name = arenas.interner.resolve_ref(entry.name_sym)
                var is_closure = (
                    tr_e_name == "##__mojo_closure__##"
                    or tr_e_name == "##__mojo_closure_imm__##"
                    or tr_e_name == "##__mojo_closure_mut__##"
                    or tr_e_name == "##__mojo_closure_deinit__##"
                )
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.canonical_trait), True, arenas
                )
                if props.immediate_parents >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx, Int(props.immediate_parents), True, arenas
                    )
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.params), True, arenas
                )
                var pre_pmap = self._build_param_decl_map(decl_id)
                var pre_resolver = self._make_resolver(arenas, pre_pmap)
                var anc_pair = extract_trait_ref_ancestors(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    Int(props.canonical_trait),
                    Int(props.immediate_parents),
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    pre_resolver,
                    decl_id,
                )
                var trait_param_res = (
                    self._decode_trait_param_decls_and_intern_ref(
                        archive_idx,
                        decl_id,
                        members_scope,
                        entry.owner_module,
                        Int(props.params),
                        is_pub,
                        props.convention,
                        linear_msg,
                        is_closure,
                        ImmSpan(anc_pair[0]),
                        ImmSpan(anc_pair[1]),
                        arenas,
                    )
                )
                var pdecls = trait_param_res[0]
                var tref = trait_param_res[1]
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.signature), True, arenas
                )
                var pmap = self._build_param_decl_map(decl_id)
                var resolver = self._make_resolver(arenas, pmap)
                var sig_tid = lower_type_attr_to_type_id(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    Int(props.signature),
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                var where_list = extract_type_signature_constraints(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    Int(props.signature),
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                var conf_list = extract_trait_type_conformances(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    Int(props.canonical_trait),
                    Int(props.immediate_parents),
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                if sig_tid.is_valid() and Int(sig_tid.raw) < Int(
                    arenas.types.count()
                ):
                    if case .type_signature(t_pspan) = arenas.types.get(
                        sig_tid
                    ).kind:
                        arenas.decls.set_param_specs(decl_id, t_pspan)
                var where_span = arenas.decls.push_constraints(
                    ImmSpan(where_list)
                )
                var conf_span = arenas.decls.push_conformance_specs(
                    ImmSpan(conf_list)
                )
                var tr_tid = arenas.types.intern(TypeKind.trait_type(tref))
                var meta_tid = arenas.types.make_meta_type(tr_tid)
                _ = arenas.decls.set_signature(
                    decl_id,
                    DeclSignature(
                        decl_id,
                        meta_tid,
                        pdecls,
                        where_span,
                        conf_span,
                        members_scope,
                        is_pub,
                        props.convention,
                        linear_msg,
                        False,
                    ),
                )

            elif op_kind == MojocOpKind.lit_extension_decl:
                var props = LitExtensionDeclProps.read(pc)
                var is_pub = True
                if props.sym_visibility >= 0:
                    var vsym = self.archives[
                        Int(archive_idx)
                    ].cache.get_string_attr_sym(
                        self.archives[Int(archive_idx)].bc,
                        Int(props.sym_visibility),
                        arenas.interner,
                    )
                    is_pub = arenas.interner.resolve_ref(vsym) != "private"
                var members_scope = arenas.scopes.create_scope(
                    ScopeKind.extension_scope, entry.scope, decl_id
                )
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.params), True, arenas
                )
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.signature), True, arenas
                )
                if props.target_struct >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx, Int(props.target_struct), True, arenas
                    )
                if props.canonical_trait >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx, Int(props.canonical_trait), True, arenas
                    )
                if props.immediate_parents >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx, Int(props.immediate_parents), True, arenas
                    )
                var pdecls = self._decode_param_decls(
                    archive_idx,
                    decl_id,
                    members_scope,
                    entry.owner_module,
                    Int(props.params),
                    False,
                    arenas,
                )
                var pmap = self._build_param_decl_map(decl_id)
                var resolver = self._make_resolver(arenas, pmap)
                var sig_tid = lower_type_attr_to_type_id(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    Int(props.signature),
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                var where_list = extract_type_signature_constraints(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    Int(props.signature),
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                var conf_list = extract_trait_type_conformances(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    Int(props.canonical_trait),
                    Int(props.immediate_parents),
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                var target_tid = arenas.types.none_type()
                var target_is_sym = False
                var target_decl = DeclId.INVALID
                if props.target_struct >= 0:
                    self.archives[Int(archive_idx)].cache.decode_attr(
                        self.archives[Int(archive_idx)].bc,
                        Int(props.target_struct),
                        arenas.interner,
                    )
                    var ts_rec = (
                        self.archives[Int(archive_idx)]
                        .cache.attrs[Int(props.target_struct)]
                        .copy()
                    )
                    if ts_rec.dialect_code == DIALECT_BUILTIN and (
                        ts_rec.tag == 4 or ts_rec.tag == 5
                    ):
                        target_is_sym = True
                        var tparts = self.archives[
                            Int(archive_idx)
                        ].cache.get_symbol_ref_parts(
                            self.archives[Int(archive_idx)].bc,
                            Int(props.target_struct),
                            arenas.interner,
                        )
                        target_decl = resolver.resolve_symbol_ref(
                            ImmSpan(tparts)
                        )
                    else:
                        target_tid = arenas.types.make_meta_type(
                            lower_type_attr_to_type_id(
                                self.archives[Int(archive_idx)].cache,
                                self.archives[Int(archive_idx)].bc,
                                Int(props.target_struct),
                                arenas.interner,
                                arenas.types,
                                arenas.param_exprs,
                                arenas.origins,
                                arenas.traits,
                                arenas.constraints,
                                resolver,
                            )
                        )
                if sig_tid.is_valid() and Int(sig_tid.raw) < Int(
                    arenas.types.count()
                ):
                    if case .type_signature(t_pspan) = arenas.types.get(
                        sig_tid
                    ).kind:
                        arenas.decls.set_param_specs(decl_id, t_pspan)
                var where_span = arenas.decls.push_constraints(
                    ImmSpan(where_list)
                )
                var conf_span = arenas.decls.push_conformance_specs(
                    ImmSpan(conf_list)
                )
                if target_is_sym:
                    if target_decl.is_valid():
                        if not arenas.decls.get_entry(
                            target_decl
                        ).resolvedness.at_least(DeclResolvedness.signature):
                            self.resolve_mojoc_signature(target_decl, arenas)
                        var t_st = arenas.types.intern(
                            TypeKind.struct_type(target_decl, SliceSpan.EMPTY)
                        )
                        if arenas.decls.get_entry(
                            target_decl
                        ).resolvedness.at_least(DeclResolvedness.signature):
                            var t_sig_tid = arenas.decls.get_signature(
                                target_decl
                            ).type_id
                            if case .meta_type(inner_st) = arenas.types.get(
                                t_sig_tid
                            ).kind:
                                t_st = inner_st
                        target_tid = arenas.types.make_meta_type(t_st)
                    else:
                        target_tid = arenas.types.make_meta_type(
                            arenas.types.intern(
                                TypeKind.struct_type(
                                    DeclId.INVALID, SliceSpan.EMPTY
                                )
                            )
                        )
                _ = arenas.decls.set_signature(
                    decl_id,
                    DeclSignature(
                        decl_id,
                        target_tid,
                        pdecls,
                        where_span,
                        conf_span,
                        members_scope,
                        is_pub,
                        TypeConvention.memory_only,
                        0,
                        False,
                    ),
                )

            elif op_kind == MojocOpKind.lit_fn:
                var props = LitFnProps.read(pc)
                var is_pub = True
                if props.sym_visibility >= 0:
                    var vsym = self.archives[
                        Int(archive_idx)
                    ].cache.get_string_attr_sym(
                        self.archives[Int(archive_idx)].bc,
                        Int(props.sym_visibility),
                        arenas.interner,
                    )
                    is_pub = arenas.interner.resolve_ref(vsym) != "private"
                var fn_scope = arenas.scopes.create_scope(
                    ScopeKind.fn_scope, entry.scope, decl_id
                )
                # Walk signature attributes BEFORE _decode_param_decls — never enter isolated lit.fn body
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.function_type), True, arenas
                )
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.func_type_generator), True, arenas
                )
                if props.resolved_full_signature >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx,
                        Int(props.resolved_full_signature),
                        True,
                        arenas,
                    )
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.params), True, arenas
                )
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.decorators), True, arenas
                )
                if props.fn_attrs >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx, Int(props.fn_attrs), True, arenas
                    )
                if props.fn_arg_attrs >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx, Int(props.fn_arg_attrs), True, arenas
                    )
                if props.default_fn_ref >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx, Int(props.default_fn_ref), True, arenas
                    )
                if props.defaulted_trait_fn >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx, Int(props.defaulted_trait_fn), True, arenas
                    )
                if props.inherited_from >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx, Int(props.inherited_from), True, arenas
                    )
                var pdecls = self._decode_param_decls(
                    archive_idx,
                    decl_id,
                    fn_scope,
                    entry.owner_module,
                    Int(props.params),
                    False,
                    arenas,
                    entry.parent_decl,
                )

                var pmap = self._build_param_decl_map(
                    decl_id, entry.parent_decl
                )
                var resolver = self._make_resolver(arenas, pmap)
                var sig_attr_idx = Int(props.func_type_generator)
                var fn_tid = lower_type_attr_to_type_id(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    sig_attr_idx,
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                var gen_tp = SliceSpan.EMPTY
                if case .generator_type(gt_tp, gt_body, _) = arenas.types.get(
                    fn_tid
                ).kind:
                    gen_tp = gt_tp
                    fn_tid = gt_body

                var is_fn_type = False
                if case .fn_type(_, _, _, _) = arenas.types.get(fn_tid).kind:
                    is_fn_type = True
                if not is_fn_type:
                    if props.resolved_full_signature >= 0:
                        var rfs_tid = lower_type_attr_to_type_id(
                            self.archives[Int(archive_idx)].cache,
                            self.archives[Int(archive_idx)].bc,
                            Int(props.resolved_full_signature),
                            arenas.interner,
                            arenas.types,
                            arenas.param_exprs,
                            arenas.origins,
                            arenas.traits,
                            arenas.constraints,
                            resolver,
                        )
                        if case .generator_type(
                            r_tp, r_body, _
                        ) = arenas.types.get(rfs_tid).kind:
                            if gen_tp.is_empty():
                                gen_tp = r_tp
                            rfs_tid = r_body
                        if case .fn_type(_, _, _, _) = arenas.types.get(
                            rfs_tid
                        ).kind:
                            fn_tid = rfs_tid
                            sig_attr_idx = Int(props.resolved_full_signature)
                            is_fn_type = True
                    if not is_fn_type and sig_attr_idx < 0:
                        fn_tid = lower_type_attr_to_type_id(
                            self.archives[Int(archive_idx)].cache,
                            self.archives[Int(archive_idx)].bc,
                            Int(props.function_type),
                            arenas.interner,
                            arenas.types,
                            arenas.param_exprs,
                            arenas.origins,
                            arenas.traits,
                            arenas.constraints,
                            resolver,
                        )

                var allow_legacy = False
                var fn_param_specs = SliceSpan.EMPTY
                var fn_kind = arenas.types.get(fn_tid).kind
                if case .fn_type(tp, ap, ret, midx) = fn_kind:
                    var meta = arenas.types.fn_metadata(midx)
                    var final_tp = gen_tp if tp.is_empty() else tp
                    fn_param_specs = final_tp
                    if props.is_static >= 0:
                        self.archives[Int(archive_idx)].cache.decode_attr(
                            self.archives[Int(archive_idx)].bc,
                            Int(props.is_static),
                            arenas.interner,
                        )
                        var st_rec = (
                            self.archives[Int(archive_idx)]
                            .cache.attrs[Int(props.is_static)]
                            .copy()
                        )
                        if st_rec.dialect_code == DIALECT_BUILTIN and (
                            st_rec.tag == 7 or st_rec.int_val0 != 0
                        ):
                            meta.is_static = True
                        elif st_rec.dialect_code != DIALECT_BUILTIN:
                            meta.is_static = True
                    if props.implicit_conversion >= 0:
                        self.archives[Int(archive_idx)].cache.decode_attr(
                            self.archives[Int(archive_idx)].bc,
                            Int(props.implicit_conversion),
                            arenas.interner,
                        )
                        if (
                            self.archives[Int(archive_idx)]
                            .cache.attrs[Int(props.implicit_conversion)]
                            .int_val0
                            != 0
                        ):
                            meta.is_implicit = True
                    if props.fn_attrs >= 0:
                        self.archives[Int(archive_idx)].cache.decode_attr(
                            self.archives[Int(archive_idx)].bc,
                            Int(props.fn_attrs),
                            arenas.interner,
                        )
                        var fa_rec = (
                            self.archives[Int(archive_idx)]
                            .cache.attrs[Int(props.fn_attrs)]
                            .copy()
                        )
                        if (
                            fa_rec.dialect_code == DIALECT_BUILTIN
                            and fa_rec.tag == 1
                        ):
                            var i = 0
                            while i + 1 < Int(fa_rec.pair_span.count):
                                var k_idx = Int(
                                    self.archives[
                                        Int(archive_idx)
                                    ].cache.u32_pool[
                                        Int(fa_rec.pair_span.start) + i
                                    ]
                                )
                                var ksym = self.archives[
                                    Int(archive_idx)
                                ].cache.get_string_attr_sym(
                                    self.archives[Int(archive_idx)].bc,
                                    k_idx,
                                    arenas.interner,
                                )
                                var kstr = arenas.interner.resolve_ref(ksym)
                                if (
                                    kstr == "comptime_only"
                                    or kstr == "__comptime_only"
                                ):
                                    meta.is_comptime_only = True
                                elif (
                                    kstr == "__allow_legacy_any_origin_fields"
                                    or kstr == "allow_legacy_any_origin_fields"
                                ):
                                    meta.allow_legacy_any_origin_fields = True
                                    allow_legacy = True
                                elif (
                                    kstr == "__unsafe_nested_origins_read_only"
                                ):
                                    if (
                                        meta.nested_origin_access
                                        == FnMetadata.NESTED_UNRESTRICTED
                                    ):
                                        meta.nested_origin_access = (
                                            FnMetadata.NESTED_READ_ONLY
                                        )
                                elif (
                                    kstr == "__unsafe_nested_origins_read_none"
                                ):
                                    meta.nested_origin_access = (
                                        FnMetadata.NESTED_READ_NONE
                                    )
                                i += 2
                    if props.decorators >= 0:
                        self.archives[Int(archive_idx)].cache.decode_attr(
                            self.archives[Int(archive_idx)].bc,
                            Int(props.decorators),
                            arenas.interner,
                        )
                        var dec_span = (
                            self.archives[Int(archive_idx)]
                            .cache.attrs[Int(props.decorators)]
                            .child_attrs
                        )
                        for di in range(Int(dec_span.count)):
                            var d_idx = Int(
                                self.archives[Int(archive_idx)].cache.u32_pool[
                                    Int(dec_span.start) + di
                                ]
                            )
                            var dkey = self.archives[
                                Int(archive_idx)
                            ].cache.get_any_attr_key(
                                self.archives[Int(archive_idx)].bc,
                                d_idx,
                                arenas.interner,
                            )
                            var dstr = arenas.interner.resolve_ref(dkey)
                            if (
                                dstr == "comptime_only"
                                or dstr == "__comptime_only"
                            ):
                                meta.is_comptime_only = True
                            elif (
                                dstr == "__allow_legacy_any_origin_fields"
                                or dstr == "allow_legacy_any_origin_fields"
                            ):
                                meta.allow_legacy_any_origin_fields = True
                                allow_legacy = True
                            elif dstr == "__unsafe_nested_origins_read_only":
                                if (
                                    meta.nested_origin_access
                                    == FnMetadata.NESTED_UNRESTRICTED
                                ):
                                    meta.nested_origin_access = (
                                        FnMetadata.NESTED_READ_ONLY
                                    )
                            elif dstr == "__unsafe_nested_origins_read_none":
                                meta.nested_origin_access = (
                                    FnMetadata.NESTED_READ_NONE
                                )
                    if props.fn_arg_attrs >= 0:
                        self.archives[Int(archive_idx)].cache.decode_attr(
                            self.archives[Int(archive_idx)].bc,
                            Int(props.fn_arg_attrs),
                            arenas.interner,
                        )
                        var faa_span = (
                            self.archives[Int(archive_idx)]
                            .cache.attrs[Int(props.fn_arg_attrs)]
                            .child_attrs
                        )
                        var arg_pids = List[ParamExprId](
                            capacity=Int(faa_span.count)
                        )
                        for ai in range(Int(faa_span.count)):
                            var a_idx = Int(
                                self.archives[Int(archive_idx)].cache.u32_pool[
                                    Int(faa_span.start) + ai
                                ]
                            )
                            arg_pids.append(
                                lower_attr_to_param_expr(
                                    self.archives[Int(archive_idx)].cache,
                                    self.archives[Int(archive_idx)].bc,
                                    a_idx,
                                    arenas.interner,
                                    arenas.types,
                                    arenas.param_exprs,
                                    arenas.origins,
                                    arenas.traits,
                                    arenas.constraints,
                                    resolver,
                                )
                            )
                        meta.arg_attrs_span = arenas.types.intern_param_slice(
                            ImmSpan(arg_pids)
                        )
                    var new_midx = arenas.types.intern_fn_metadata(meta)
                    fn_tid = arenas.types.intern(
                        TypeKind.fn_type(final_tp, ap, ret, new_midx)
                    )

                var where_list = extract_func_type_body_constraints(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    sig_attr_idx,
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                if (
                    len(where_list) == 0
                    and sig_attr_idx != Int(props.func_type_generator)
                    and props.func_type_generator >= 0
                ):
                    where_list = extract_func_type_body_constraints(
                        self.archives[Int(archive_idx)].cache,
                        self.archives[Int(archive_idx)].bc,
                        Int(props.func_type_generator),
                        arenas.interner,
                        arenas.types,
                        arenas.param_exprs,
                        arenas.origins,
                        arenas.traits,
                        arenas.constraints,
                        resolver,
                    )
                var where_span = arenas.decls.push_constraints(
                    ImmSpan(where_list)
                )

                _ = arenas.decls.set_signature(
                    decl_id,
                    DeclSignature(
                        decl_id,
                        fn_tid,
                        pdecls,
                        where_span,
                        SliceSpan.EMPTY,
                        fn_scope,
                        is_pub,
                        TypeConvention.memory_only,
                        0,
                        allow_legacy,
                    ),
                )
                if not fn_param_specs.is_empty():
                    arenas.decls.set_param_specs(decl_id, fn_param_specs)

            elif op_kind == MojocOpKind.lit_alias_decl:
                var props = LitAliasDeclProps.read(pc)
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.param_decl), True, arenas
                )
                if props.value >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx, Int(props.value), True, arenas
                    )
                self.archives[Int(archive_idx)].cache.decode_attr(
                    self.archives[Int(archive_idx)].bc,
                    Int(props.param_decl),
                    arenas.interner,
                )
                var pt_idx = Int(
                    self.archives[Int(archive_idx)]
                    .cache.attrs[Int(props.param_decl)]
                    .type_idx
                )
                var pmap = self._build_param_decl_map(decl_id)
                var resolver = self._make_resolver(arenas, pmap)
                var alias_tid = lower_type_to_type_id(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    pt_idx,
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                _ = arenas.decls.set_signature(
                    decl_id,
                    DeclSignature(
                        decl_id,
                        alias_tid,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        ScopeId.INVALID,
                        True,
                        TypeConvention.memory_only,
                        0,
                        False,
                    ),
                )

            elif op_kind == MojocOpKind.lit_struct_field:
                var props = LitStructFieldProps.read(pc)
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.field_type), True, arenas
                )
                var pmap = self._build_param_decl_map(entry.parent_decl)
                var resolver = self._make_resolver(arenas, pmap)
                var ftid = lower_type_attr_to_type_id(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    Int(props.field_type),
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                _ = arenas.decls.set_signature(
                    decl_id,
                    DeclSignature(
                        decl_id,
                        ftid,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        ScopeId.INVALID,
                        True,
                        TypeConvention.memory_only,
                        0,
                        props.allow_legacy_any_origin >= 0,
                    ),
                )

            elif op_kind == MojocOpKind.lit_enum_case:
                var props = LitEnumCaseProps.read(pc)
                var ctid = arenas.types.none_type()
                if entry.parent_decl.is_valid():
                    if arenas.decls.has_signature(entry.parent_decl):
                        ctid = arenas.decls.get_signature(
                            entry.parent_decl
                        ).type_id
                    else:
                        ctid = arenas.types.intern(
                            TypeKind.struct_type(
                                entry.parent_decl, SliceSpan.EMPTY
                            )
                        )
                if props.payload_types >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx, Int(props.payload_types), True, arenas
                    )
                    self.archives[Int(archive_idx)].cache.decode_attr(
                        self.archives[Int(archive_idx)].bc,
                        Int(props.payload_types),
                        arenas.interner,
                    )
                    var pt_span = (
                        self.archives[Int(archive_idx)]
                        .cache.attrs[Int(props.payload_types)]
                        .child_attrs
                    )
                    if Int(pt_span.count) > 0:
                        var pmap = self._build_param_decl_map(entry.parent_decl)
                        var resolver = self._make_resolver(arenas, pmap)
                        var pt_tids = List[TypeId](capacity=Int(pt_span.count))
                        for i in range(Int(pt_span.count)):
                            var pt_i = Int(
                                self.archives[Int(archive_idx)].cache.u32_pool[
                                    Int(pt_span.start) + i
                                ]
                            )
                            pt_tids.append(
                                lower_type_attr_to_type_id(
                                    self.archives[Int(archive_idx)].cache,
                                    self.archives[Int(archive_idx)].bc,
                                    pt_i,
                                    arenas.interner,
                                    arenas.types,
                                    arenas.param_exprs,
                                    arenas.origins,
                                    arenas.traits,
                                    arenas.constraints,
                                    resolver,
                                )
                            )
                        ctid = arenas.types.intern(
                            TypeKind.tuple_type(
                                arenas.types.intern_type_slice(ImmSpan(pt_tids))
                            )
                        )
                _ = arenas.decls.set_signature(
                    decl_id,
                    DeclSignature(
                        decl_id,
                        ctid,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        ScopeId.INVALID,
                        True,
                        TypeConvention.memory_only,
                        0,
                        False,
                    ),
                )

            elif op_kind == MojocOpKind.lit_var_decl:
                var props = LitVarDeclProps.read(pc)
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.param_decl), True, arenas
                )
                self.archives[Int(archive_idx)].cache.decode_attr(
                    self.archives[Int(archive_idx)].bc,
                    Int(props.param_decl),
                    arenas.interner,
                )
                var pt_idx = Int(
                    self.archives[Int(archive_idx)]
                    .cache.attrs[Int(props.param_decl)]
                    .type_idx
                )
                var pmap = self._build_param_decl_map(entry.parent_decl)
                var resolver = self._make_resolver(arenas, pmap)
                var vtid = lower_type_to_type_id(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    pt_idx,
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                _ = arenas.decls.set_signature(
                    decl_id,
                    DeclSignature(
                        decl_id,
                        vtid,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        ScopeId.INVALID,
                        True,
                        TypeConvention.memory_only,
                        0,
                        False,
                    ),
                )

            elif op_kind == MojocOpKind.kgen_conformance:
                var props = KgenConformanceProps.read(pc)
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.trait_symbol), True, arenas
                )
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.constraint), True, arenas
                )
                if props.immediate_parents >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx, Int(props.immediate_parents), True, arenas
                    )
                var pmap = self._build_param_decl_map(entry.parent_decl)
                var resolver = self._make_resolver(arenas, pmap)
                var tref = lower_trait_symbol_attr(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    Int(props.trait_symbol),
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                var cid = lower_constraint_attr(
                    self.archives[Int(archive_idx)].cache,
                    self.archives[Int(archive_idx)].bc,
                    Int(props.constraint),
                    arenas.interner,
                    arenas.types,
                    arenas.param_exprs,
                    arenas.origins,
                    arenas.traits,
                    arenas.constraints,
                    resolver,
                )
                var else_sym = StringInterner.SYM_EMPTY
                if cid.is_valid():
                    else_sym = arenas.constraints.get(cid).else_message_sym
                var cspecs: List[ConformanceSpec] = [
                    ConformanceSpec(tref, cid, False, else_sym)
                ]
                var cspan = arenas.decls.push_conformance_specs(ImmSpan(cspecs))
                _ = arenas.decls.set_signature(
                    decl_id,
                    DeclSignature(
                        decl_id,
                        arenas.types.none_type(),
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        cspan,
                        ScopeId.INVALID,
                        True,
                        TypeConvention.memory_only,
                        0,
                        False,
                    ),
                )

            elif op_kind == MojocOpKind.kgen_witness:
                var props = KgenWitnessProps.read(pc)
                _ = self.walk_attr_refs(
                    archive_idx, Int(props.value), True, arenas
                )
                _ = arenas.decls.set_signature(
                    decl_id,
                    DeclSignature(
                        decl_id,
                        arenas.types.none_type(),
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        ScopeId.INVALID,
                        True,
                        TypeConvention.memory_only,
                        0,
                        False,
                    ),
                )

            else:
                if op_kind == MojocOpKind.lit_import:
                    var props = LitImportProps.read(pc)
                    _ = props
                elif op_kind == MojocOpKind.lit_unresolved_import:
                    var props = LitUnresolvedImportProps.read(pc)
                    _ = props
                var fallback_tid = arenas.types.intern(
                    TypeKind.module_type(entry.owner_module)
                )
                _ = arenas.decls.set_signature(
                    decl_id,
                    DeclSignature(
                        decl_id,
                        fallback_tid,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        ScopeId.INVALID,
                        True,
                        TypeConvention.memory_only,
                        0,
                        False,
                    ),
                )
        finally:
            self._pop_active(decl_id)

    def materialize_mojoc_body(
        mut self, decl_id: DeclId, mut arenas: MojocArenas
    ) raises:
        """Stage 2 lazy body materialization (signature -> body)."""
        if not decl_id.is_valid():
            return
        self.resolve_mojoc_signature(decl_id, arenas)
        var entry = arenas.decls.get_entry(decl_id).copy()
        if entry.resolvedness.at_least(DeclResolvedness.body):
            return
        if self._is_active(decl_id):
            return

        var arch_opt = self.decl_to_archive.find(decl_id)
        if not arch_opt:
            return
        var archive_idx = arch_opt.value()
        self.active_decls.append(decl_id)

        try:
            self.archives[Int(archive_idx)].ensure_raw_loaded()
            var region_sec_off = BytecodeHandleCodec.region_offset(
                entry.bytecode_handle
            )
            var child_decls = List[DeclId]()
            var witness_impls = List[ConformanceId]()
            var comptime_val: Optional[PValue] = None

            if entry.kind == DeclKind.alias_decl:
                var op_off = BytecodeHandleCodec.op_offset(
                    entry.bytecode_handle
                )
                var bc_len = self.archives[Int(archive_idx)].bc.raw_len()
                var cur = self.archives[Int(archive_idx)].bc.cursor_at(
                    op_off, bc_len
                )
                var op_hdr = self.archives[Int(archive_idx)].bc.read_op_header(
                    cur
                )
                var pc = self.archives[Int(archive_idx)].bc.prop_cursor(
                    op_hdr.prop_idx
                )
                var props = LitAliasDeclProps.read(pc)
                if props.value >= 0:
                    var pmap = self._build_param_decl_map(entry.parent_decl)
                    var resolver = self._make_resolver(arenas, pmap)
                    var pid = lower_attr_to_param_expr(
                        self.archives[Int(archive_idx)].cache,
                        self.archives[Int(archive_idx)].bc,
                        Int(props.value),
                        arenas.interner,
                        arenas.types,
                        arenas.param_exprs,
                        arenas.origins,
                        arenas.traits,
                        arenas.constraints,
                        resolver,
                    )
                    if case .value(pv) = arenas.param_exprs.get(pid):
                        comptime_val = pv
                    else:
                        comptime_val = PValue.symbolic_param_expr(pid)

            elif entry.kind == DeclKind.conformance_decl:
                var sig = arenas.decls.get_signature(decl_id).copy()
                var specs = arenas.decls.conformance_specs_view(
                    sig.conformances
                )
                var spec = specs[0] if len(specs) > 0 else ConformanceSpec(
                    TraitRefId.INVALID, ConstraintId.INVALID, False, 0
                )
                var witness_recs = List[WitnessRecord]()
                if region_sec_off > 0:
                    var witness_ops = List[ParsedOpHeader]()
                    var bc_len = self.archives[Int(archive_idx)].bc.raw_len()
                    var sc = self.archives[Int(archive_idx)].bc.cursor_at(
                        region_sec_off, bc_len
                    )
                    var sec = MLIRBytecodeFile.read_section_header(sc)
                    _ = sc^
                    var rc = self.archives[Int(archive_idx)].bc.cursor_at(
                        sec.payload_start, sec.payload_start + sec.payload_len
                    )
                    var reg = MLIRBytecodeFile.read_region_header(rc)
                    for _ in range(reg.num_blocks):
                        var blk = MLIRBytecodeFile.read_block_header(rc)
                        for _ in range(blk.num_ops):
                            var ch = self.archives[
                                Int(archive_idx)
                            ].bc.read_op_header(rc)
                            self.archives[Int(archive_idx)].bc.skip_op_regions(
                                rc, ch
                            )
                            witness_ops.append(ch^)
                    _ = rc^
                    for wi in range(len(witness_ops)):
                        var ch = witness_ops[wi].copy()
                        var ch_kind = self.archives[
                            Int(archive_idx)
                        ].bc.op_kind(ch)
                        var ch_handle = BytecodeHandleCodec.encode(
                            archive_idx,
                            UInt32(ch.op_header_offset),
                            UInt32(ch.region_section_offset),
                        )
                        if ch_kind == MojocOpKind.kgen_witness:
                            var wpc = self.archives[
                                Int(archive_idx)
                            ].bc.prop_cursor(ch.prop_idx)
                            var wprops = KgenWitnessProps.read(wpc)
                            var wsym = self.archives[
                                Int(archive_idx)
                            ].cache.get_string_attr_sym(
                                self.archives[Int(archive_idx)].bc,
                                Int(wprops.sym_name),
                                arenas.interner,
                            )
                            # Walk witness value at signature-only depth!
                            _ = self.walk_attr_refs(
                                archive_idx, Int(wprops.value), True, arenas
                            )
                            var wd = arenas.decls.alloc_decl(
                                DeclEntry(
                                    DeclKind.witness_decl,
                                    DeclOriginSource.mojoc_bytecode,
                                    DeclResolvedness.unparsed,
                                    wsym,
                                    decl_id,
                                    entry.owner_module,
                                    entry.scope,
                                    FileSpan.INVALID,
                                    False,
                                    DiagId.INVALID,
                                    DeclEntry.INVALID_ARENA_IDX,
                                    DeclEntry.INVALID_ARENA_IDX,
                                    ch_handle,
                                )
                            )
                            self.decl_to_archive[wd] = archive_idx
                            self.decl_op_kinds[wd] = MojocOpKind.kgen_witness
                            self.resolve_mojoc_signature(wd, arenas)
                            child_decls.append(wd)
                            var pmap = self._build_param_decl_map(
                                entry.parent_decl
                            )
                            var resolver = self._make_resolver(arenas, pmap)
                            var wpid = lower_attr_to_param_expr(
                                self.archives[Int(archive_idx)].cache,
                                self.archives[Int(archive_idx)].bc,
                                Int(wprops.value),
                                arenas.interner,
                                arenas.types,
                                arenas.param_exprs,
                                arenas.origins,
                                arenas.traits,
                                arenas.constraints,
                                resolver,
                            )
                            witness_recs.append(
                                WitnessRecord(
                                    DeclId.INVALID,
                                    wd,
                                    WitnessKind.fn_witness(wd, wpid),
                                    True,
                                )
                            )
                var wspan = arenas.conformances.push_witnesses(
                    ImmSpan(witness_recs)
                )
                var c_id = arenas.conformances.add_conformance(
                    ConformanceRecord(
                        entry.parent_decl,
                        spec,
                        ConformanceSourceKind.struct_decl,
                        decl_id,
                        SliceSpan.EMPTY,
                        wspan,
                        False,
                        DiagId.INVALID,
                    )
                )
                witness_impls.append(c_id)

            elif entry.kind == DeclKind.fn_decl:
                # Decode fn body ops/attrs/types recursively on demand
                if region_sec_off > 0:
                    var bc_len = self.archives[Int(archive_idx)].bc.raw_len()
                    var sc = self.archives[Int(archive_idx)].bc.cursor_at(
                        region_sec_off, bc_len
                    )
                    var sec = MLIRBytecodeFile.read_section_header(sc)
                    _ = self._walk_fn_body_region(
                        archive_idx,
                        sec.payload_start,
                        sec.payload_start + sec.payload_len,
                        arenas,
                    )

            else:
                # Container ops: package, file_module, struct/enum/union, trait, extension, import
                if region_sec_off > 0:
                    var members_scope = arenas.decls.get_signature(
                        decl_id
                    ).members_scope
                    if not members_scope.is_valid():
                        members_scope = entry.scope
                    var child_ops = List[ParsedOpHeader]()
                    var bc_len = self.archives[Int(archive_idx)].bc.raw_len()
                    var sc = self.archives[Int(archive_idx)].bc.cursor_at(
                        region_sec_off, bc_len
                    )
                    var sec = MLIRBytecodeFile.read_section_header(sc)
                    _ = sc^
                    var rc = self.archives[Int(archive_idx)].bc.cursor_at(
                        sec.payload_start, sec.payload_start + sec.payload_len
                    )
                    var reg = MLIRBytecodeFile.read_region_header(rc)
                    for _ in range(reg.num_blocks):
                        var blk = MLIRBytecodeFile.read_block_header(rc)
                        for _ in range(blk.num_ops):
                            var ch = self.archives[
                                Int(archive_idx)
                            ].bc.read_op_header(rc)
                            self.archives[Int(archive_idx)].bc.skip_op_regions(
                                rc, ch
                            )
                            child_ops.append(ch^)
                    _ = rc^
                    for ci in range(len(child_ops)):
                        var ch = child_ops[ci].copy()
                        var ch_kind = self.archives[
                            Int(archive_idx)
                        ].bc.op_kind(ch)
                        self._materialize_container_child(
                            archive_idx,
                            decl_id,
                            members_scope,
                            entry.owner_module,
                            ch,
                            ch_kind,
                            child_decls,
                            witness_impls,
                            arenas,
                        )
                if (
                    entry.kind == DeclKind.struct_decl
                    or entry.kind == DeclKind.enum_decl
                    or entry.kind == DeclKind.union_decl
                ) and arenas.decls.has_signature(decl_id):
                    var sig_confs = arenas.decls.conformance_specs_view(
                        arenas.decls.get_signature(decl_id).conformances
                    )
                    var sig_spec_list = List[ConformanceSpec](
                        capacity=len(sig_confs)
                    )
                    for si in range(len(sig_confs)):
                        sig_spec_list.append(sig_confs[si])
                    var existing_cids = (
                        arenas.conformances.conformances_for_target(decl_id)
                    )
                    for si in range(len(sig_spec_list)):
                        var sp = sig_spec_list[si]
                        if not sp.trait_ref.is_valid():
                            continue
                        var covered = False
                        for ei in range(len(existing_cids)):
                            var rec = arenas.conformances.get(
                                existing_cids[ei]
                            ).copy()
                            if (
                                not rec.is_erroneous
                                and rec.spec.trait_ref == sp.trait_ref
                                and rec.spec.is_negated == sp.is_negated
                            ):
                                covered = True
                                break
                        if not covered:
                            var cid = arenas.conformances.add_conformance(
                                ConformanceRecord(
                                    decl_id,
                                    sp,
                                    ConformanceSourceKind.struct_decl,
                                    decl_id,
                                    SliceSpan.EMPTY,
                                    SliceSpan.EMPTY,
                                    False,
                                    DiagId.INVALID,
                                )
                            )
                            witness_impls.append(cid)
                            existing_cids.append(cid)

            var ch_span = arenas.decls.push_decl_ids(ImmSpan(child_decls))
            var wi_span = arenas.decls.push_conformance_ids(
                ImmSpan(witness_impls)
            )
            _ = arenas.decls.set_body(
                decl_id,
                DeclBody(
                    decl_id,
                    StmtId.INVALID,
                    ExprId.INVALID,
                    comptime_val,
                    ch_span,
                    wi_span,
                ),
            )
        finally:
            self._pop_active(decl_id)

    def _materialize_container_child(
        mut self,
        archive_idx: UInt16,
        parent_decl: DeclId,
        parent_scope: ScopeId,
        owner_module: ModuleId,
        ch: ParsedOpHeader,
        ch_kind: MojocOpKind,
        mut child_decls: List[DeclId],
        mut witness_impls: List[ConformanceId],
        mut arenas: MojocArenas,
    ) raises:
        var ch_handle = BytecodeHandleCodec.encode(
            archive_idx,
            UInt32(ch.op_header_offset),
            UInt32(ch.region_section_offset),
        )
        if ch_kind == MojocOpKind.lit_unresolved_wildcard_import:
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
            var props = LitUnresolvedWildcardImportProps.read(pc)
            self.archives[Int(archive_idx)].cache.decode_attr(
                self.archives[Int(archive_idx)].bc,
                Int(props.module_path),
                arenas.interner,
            )
            var comp_span = (
                self.archives[Int(archive_idx)]
                .cache.attrs[Int(props.module_path)]
                .child_attrs
            )
            var path_syms = List[UInt32](capacity=Int(comp_span.count))
            for i in range(Int(comp_span.count)):
                var s_idx = Int(
                    self.archives[Int(archive_idx)].cache.u32_pool[
                        Int(comp_span.start) + i
                    ]
                )
                path_syms.append(
                    self.archives[Int(archive_idx)].cache.get_string_attr_sym(
                        self.archives[Int(archive_idx)].bc,
                        s_idx,
                        arenas.interner,
                    )
                )
            arenas.scopes.add_wildcard_import(
                parent_scope, ImmSpan(path_syms), FileSpan.INVALID
            )
            return

        var kind: DeclKind
        var ml_sym_name_sym = StringInterner.SYM_EMPTY
        var user_sym = StringInterner.SYM_EMPTY
        var has_ml_sym = False

        if ch_kind == MojocOpKind.lit_package:
            kind = DeclKind.package_decl
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
            var props = LitPackageProps.read(pc)
            ml_sym_name_sym = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(props.sym_name),
                arenas.interner,
            )
            user_sym = ml_sym_name_sym
            has_ml_sym = True
        elif ch_kind == MojocOpKind.lit_file_module:
            kind = DeclKind.file_module_decl
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
            var props = LitFileModuleProps.read(pc)
            ml_sym_name_sym = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(props.sym_name),
                arenas.interner,
            )
            user_sym = ml_sym_name_sym
            has_ml_sym = True
        elif ch_kind == MojocOpKind.lit_struct_decl:
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
            var props = LitStructDeclProps.read(
                pc, self.archives[Int(archive_idx)].cache.schema_profile
            )
            var is_enum = False
            var is_union = False
            if props.is_enum >= 0:
                is_enum = self.archives[Int(archive_idx)].cache.get_bool_attr(
                    self.archives[Int(archive_idx)].bc,
                    Int(props.is_enum),
                    arenas.interner,
                )
            if props.is_union >= 0:
                is_union = self.archives[Int(archive_idx)].cache.get_bool_attr(
                    self.archives[Int(archive_idx)].bc,
                    Int(props.is_union),
                    arenas.interner,
                )
            if is_union:
                kind = DeclKind.union_decl
            elif is_enum:
                kind = DeclKind.enum_decl
            else:
                kind = DeclKind.struct_decl
            ml_sym_name_sym = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(props.sym_name),
                arenas.interner,
            )
            user_sym = ml_sym_name_sym
            has_ml_sym = True
        elif ch_kind == MojocOpKind.lit_struct_field:
            kind = DeclKind.field_decl
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
            var props = LitStructFieldProps.read(pc)
            ml_sym_name_sym = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(props.name),
                arenas.interner,
            )
            user_sym = ml_sym_name_sym
            has_ml_sym = True
        elif ch_kind == MojocOpKind.lit_enum_case:
            kind = DeclKind.enum_case_decl
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
            var props = LitEnumCaseProps.read(pc)
            ml_sym_name_sym = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(props.name),
                arenas.interner,
            )
            user_sym = ml_sym_name_sym
            has_ml_sym = True
        elif ch_kind == MojocOpKind.lit_trait_decl:
            kind = DeclKind.trait_decl
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
            var props = LitTraitDeclProps.read(pc)
            ml_sym_name_sym = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(props.sym_name),
                arenas.interner,
            )
            user_sym = ml_sym_name_sym
            has_ml_sym = True
        elif ch_kind == MojocOpKind.lit_extension_decl:
            kind = DeclKind.extension_decl
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
            var props = LitExtensionDeclProps.read(pc)
            ml_sym_name_sym = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(props.sym_name),
                arenas.interner,
            )
            var target_leaf = String("")
            if props.target_struct_name >= 0:
                var tname_sym = self.archives[
                    Int(archive_idx)
                ].cache.get_string_attr_sym(
                    self.archives[Int(archive_idx)].bc,
                    Int(props.target_struct_name),
                    arenas.interner,
                )
                target_leaf = String(arenas.interner.resolve_ref(tname_sym))
            elif props.target_struct >= 0:
                var tparts = self.archives[
                    Int(archive_idx)
                ].cache.get_symbol_ref_parts(
                    self.archives[Int(archive_idx)].bc,
                    Int(props.target_struct),
                    arenas.interner,
                )
                if len(tparts) > 0:
                    target_leaf = String(
                        arenas.interner.resolve_ref(tparts[len(tparts) - 1])
                    )
            if target_leaf.byte_length() == 0:
                target_leaf = String(
                    arenas.interner.resolve_ref(ml_sym_name_sym)
                )
            user_sym = arenas.interner.intern(String("extension:", target_leaf))
            has_ml_sym = True
        elif ch_kind == MojocOpKind.lit_fn:
            kind = DeclKind.fn_decl
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
            var props = LitFnProps.read(pc)
            if props.sym_name >= 0:
                ml_sym_name_sym = self.archives[
                    Int(archive_idx)
                ].cache.get_string_attr_sym(
                    self.archives[Int(archive_idx)].bc,
                    Int(props.sym_name),
                    arenas.interner,
                )
                has_ml_sym = True
            if props.source_name >= 0:
                self.archives[Int(archive_idx)].cache.decode_attr(
                    self.archives[Int(archive_idx)].bc,
                    Int(props.source_name),
                    arenas.interner,
                )
                ref sn_rec = self.archives[Int(archive_idx)].cache.attrs[
                    Int(props.source_name)
                ]
                if sn_rec.dialect_code == DIALECT_BUILTIN and sn_rec.tag == 2:
                    user_sym = sn_rec.str_sym
                elif sn_rec.attr_idx0 >= 0:
                    user_sym = self.archives[
                        Int(archive_idx)
                    ].cache.get_string_attr_sym(
                        self.archives[Int(archive_idx)].bc,
                        Int(sn_rec.attr_idx0),
                        arenas.interner,
                    )
            if user_sym == 0 and has_ml_sym:
                user_sym = arenas.interner.intern(
                    demangle_fn_name(
                        arenas.interner.resolve_ref(ml_sym_name_sym)
                    )
                )
        elif ch_kind == MojocOpKind.lit_alias_decl:
            kind = DeclKind.alias_decl
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
            var props = LitAliasDeclProps.read(pc)
            self.archives[Int(archive_idx)].cache.decode_attr(
                self.archives[Int(archive_idx)].bc,
                Int(props.param_decl),
                arenas.interner,
            )
            var name_attr_idx = Int(
                self.archives[Int(archive_idx)]
                .cache.attrs[Int(props.param_decl)]
                .attr_idx0
            )
            ml_sym_name_sym = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                name_attr_idx,
                arenas.interner,
            )
            user_sym = arenas.interner.intern(
                demangle_parameter_name(
                    arenas.interner.resolve_ref(ml_sym_name_sym)
                )
            )
            has_ml_sym = True
        elif ch_kind == MojocOpKind.lit_var_decl:
            kind = DeclKind.var_decl
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
            var props = LitVarDeclProps.read(pc)
            ml_sym_name_sym = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(props.name),
                arenas.interner,
            )
            user_sym = ml_sym_name_sym
            has_ml_sym = True
        elif ch_kind == MojocOpKind.lit_import:
            kind = DeclKind.import_decl
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
            var props = LitImportProps.read(pc)
            ml_sym_name_sym = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(props.sym_name),
                arenas.interner,
            )
            user_sym = ml_sym_name_sym
            has_ml_sym = True
        elif ch_kind == MojocOpKind.lit_unresolved_import:
            kind = DeclKind.import_decl
            var pc = self.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
            var props = LitUnresolvedImportProps.read(pc)
            ml_sym_name_sym = self.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.archives[Int(archive_idx)].bc,
                Int(props.import_name),
                arenas.interner,
            )
            user_sym = ml_sym_name_sym
            has_ml_sym = True
        elif ch_kind == MojocOpKind.kgen_conformance:
            kind = DeclKind.conformance_decl
            user_sym = StringInterner.SYM_CONFORMANCE
        else:
            return

        var cd = arenas.decls.alloc_decl(
            DeclEntry(
                kind,
                DeclOriginSource.mojoc_bytecode,
                DeclResolvedness.unparsed,
                user_sym,
                parent_decl,
                owner_module,
                parent_scope,
                FileSpan.INVALID,
                False,
                DiagId.INVALID,
                DeclEntry.INVALID_ARENA_IDX,
                DeclEntry.INVALID_ARENA_IDX,
                ch_handle,
            )
        )
        self.decl_to_archive[cd] = archive_idx
        self.decl_op_kinds[cd] = ch_kind
        child_decls.append(cd)
        if (
            kind == DeclKind.struct_decl
            or kind == DeclKind.trait_decl
            or kind == DeclKind.alias_decl
            or kind == DeclKind.enum_decl
            or kind == DeclKind.union_decl
            or kind == DeclKind.import_decl
        ) and user_sym != 0:
            var parent_is_mod = False
            if arenas.decls.is_valid_id(parent_decl):
                var pk = arenas.decls.get_entry(parent_decl).kind
                parent_is_mod = (
                    pk == DeclKind.file_module_decl
                    or pk == DeclKind.package_decl
                )
            if parent_is_mod:
                var rpd = self.archives[Int(archive_idx)].root_package_decl
                if arenas.decls.is_valid_id(rpd):
                    var rp_sym = arenas.decls.get_entry(rpd).name_sym
                    if (
                        rp_sym == StringInterner.SYM_STD
                        or rp_sym == StringInterner.SYM_BUILTIN
                    ):
                        arenas.std_symbols.register_std_decl(
                            cd,
                            kind,
                            user_sym,
                            arenas.interner,
                            arenas.types,
                            arenas.param_exprs,
                        )

        if has_ml_sym:
            self.container_ml_sym_table[(parent_decl, ml_sym_name_sym)] = cd
        if user_sym != 0 and kind != DeclKind.conformance_decl:
            arenas.scopes.bind(parent_scope, user_sym, cd)
        if kind == DeclKind.conformance_decl:
            self.resolve_mojoc_signature(cd, arenas)
            self.materialize_mojoc_body(cd, arenas)
            var cbody = arenas.decls.get_body(cd).copy()
            var cids = arenas.decls.conformance_ids_view(cbody.witness_impls)
            for wi in range(len(cids)):
                witness_impls.append(cids[wi])
        elif kind == DeclKind.extension_decl:
            var ext_key = (parent_decl, user_sym)
            ref bucket = self.extension_table.setdefault(
                ext_key, List[DeclId]()
            )
            bucket.append(cd)

    def _walk_fn_body_region(
        mut self,
        archive_idx: UInt16,
        start: Int,
        end: Int,
        mut arenas: MojocArenas,
    ) raises -> Int:
        var cur_pos = start
        var rc0 = self.archives[Int(archive_idx)].bc.cursor_at(cur_pos, end)
        var reg = MLIRBytecodeFile.read_region_header(rc0)
        cur_pos = rc0.pos
        _ = rc0^

        for _ in range(reg.num_blocks):
            var rc1 = self.archives[Int(archive_idx)].bc.cursor_at(cur_pos, end)
            var blk = MLIRBytecodeFile.read_block_header(rc1)
            var blk_num_ops = blk.num_ops
            var arg_types = List[Int](capacity=len(blk.args))
            for ba in range(len(blk.args)):
                arg_types.append(blk.args[ba].type_idx)
            cur_pos = rc1.pos
            _ = rc1^

            for ba in range(len(arg_types)):
                _ = self.walk_type_refs(
                    archive_idx, arg_types[ba], True, arenas
                )

            for _ in range(blk_num_ops):
                var rc2 = self.archives[Int(archive_idx)].bc.cursor_at(
                    cur_pos, end
                )
                var op_hdr = self.archives[Int(archive_idx)].bc.read_op_header(
                    rc2
                )
                cur_pos = rc2.pos
                _ = rc2^

                if op_hdr.discardable_attrs_idx >= 0:
                    _ = self.walk_attr_refs(
                        archive_idx, op_hdr.discardable_attrs_idx, False, arenas
                    )
                for ri in range(len(op_hdr.results)):
                    _ = self.walk_type_refs(
                        archive_idx, op_hdr.results[ri], True, arenas
                    )
                if op_hdr.num_regions > 0:
                    if op_hdr.is_isolated_from_above:
                        var sub_pos = op_hdr.region_payload_start
                        var sub_end = (
                            op_hdr.region_payload_start
                            + op_hdr.region_payload_len
                        )
                        for _ in range(op_hdr.num_regions):
                            sub_pos = self._walk_fn_body_region(
                                archive_idx, sub_pos, sub_end, arenas
                            )
                        cur_pos = sub_end
                    else:
                        for _ in range(op_hdr.num_regions):
                            cur_pos = self._walk_fn_body_region(
                                archive_idx, cur_pos, end, arenas
                            )
        return cur_pos

    def lower_attr_with_fn_resolver(
        mut self,
        archive_idx: UInt16,
        attr_idx: Int,
        fn_decl: DeclId,
        parent_decl: DeclId,
        mut arenas: MojocArenas,
    ) raises -> ParamExprId:
        self.archives[Int(archive_idx)].ensure_raw_loaded()
        _ = self.walk_attr_refs(archive_idx, attr_idx, True, arenas)
        var pmap = self._build_param_decl_map(fn_decl, parent_decl)
        var resolver = self._make_resolver(arenas, pmap)
        return lower_attr_to_param_expr(
            self.archives[Int(archive_idx)].cache,
            self.archives[Int(archive_idx)].bc,
            attr_idx,
            arenas.interner,
            arenas.types,
            arenas.param_exprs,
            arenas.origins,
            arenas.traits,
            arenas.constraints,
            resolver,
        )

    def get_attr_child_attrs(
        mut self,
        archive_idx: UInt16,
        attr_idx: Int,
        mut interner: StringInterner,
    ) raises -> List[Int]:
        self.archives[Int(archive_idx)].ensure_raw_loaded()
        self.archives[Int(archive_idx)].cache.decode_attr(
            self.archives[Int(archive_idx)].bc, attr_idx, interner
        )
        var span = (
            self.archives[Int(archive_idx)].cache.attrs[attr_idx].child_attrs
        )
        var out = List[Int](capacity=Int(span.count))
        for i in range(Int(span.count)):
            out.append(
                Int(
                    self.archives[Int(archive_idx)].cache.u32_pool[
                        Int(span.start) + i
                    ]
                )
            )
        return out^
