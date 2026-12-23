"""Compiled M2b integration gate: ModuleLoader + DeclMaterializer lazy std parity & corpus smoke."""

from std.collections import ImmSpan, List
from std.os import listdir
from std.os.path import dirname, isdir, isfile, join
from std.sys import argv, stderr
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import DeclKind, DeclResolvedness
from mo_check.ir.ids import DeclId
from mo_check.ir.types import ArgConvention, PassingKind, TypeKind
from mo_check.loader.decl_bridge import DeclMaterializer, ScopeBuilder
from mo_check.loader.module_loader import (
    ModuleSpecKind,
    PackageProvider,
    is_source_package_dir,
)
from mo_check.mojoc.mpkg import (
    MojoVersion,
    detect_active_std_mojoc_header,
    find_default_std_mojoc_path,
)


def _check_lazy_13_std_symbols_plus_os_sys() raises:
    var std_path_opt = find_default_std_mojoc_path()
    if not std_path_opt:
        raise Error("active env std.mojoc not found")
    var std_hdr = detect_active_std_mojoc_header().value().copy()

    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    dm.pg.expected_mojo_version = std_hdr.mojo_version.copy()
    dm.pg.expected_mlir_checksum = std_hdr.mlir_checksum.copy()
    dm.pg.include_dirs.append(dirname(std_path_opt.value()))

    def _require_std(
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        path: List[String],
        expected_kind: DeclKind,
    ) raises -> DeclId:
        var path_str = String("std")
        for pi in range(len(path)):
            path_str += "." + path[pi]
        var d_opt = dm.lookup_user_symbol_path(diag, "std", path)
        if not d_opt:
            raise Error(t"failed to lazily resolve std symbol: {path_str}")
        var d = d_opt.value()
        ref entry = dm.arenas.decls.get_entry(d)
        if entry.kind != expected_kind:
            raise Error(t"unexpected DeclKind for std symbol: {path_str}")
        if not entry.resolvedness.at_least(DeclResolvedness.signature):
            raise Error(t"std symbol missing signature: {path_str}")
        if not dm.arenas.decls.get_signature(d).type_id.is_valid():
            raise Error(t"std symbol has invalid TypeId: {path_str}")
        return d

    # 13 required std symbols via ModuleLoader + DeclMaterializer
    var int_d = _require_std(dm, diag, ["simd", "Int"], DeclKind.alias_decl)
    var f64_d = _require_std(dm, diag, ["simd", "Float64"], DeclKind.alias_decl)
    var tuple_d = _require_std(
        dm, diag, ["builtin", "tuple", "Tuple"], DeclKind.struct_decl
    )
    var opt_d = _require_std(
        dm, diag, ["collections", "optional", "Optional"], DeclKind.struct_decl
    )
    var var_d = _require_std(
        dm, diag, ["utils", "variant", "Variant"], DeclKind.struct_decl
    )
    var simd_d = _require_std(dm, diag, ["simd", "SIMD"], DeclKind.struct_decl)
    var list_d = _require_std(
        dm, diag, ["collections", "list", "List"], DeclKind.struct_decl
    )
    var dict_d = _require_std(
        dm, diag, ["collections", "dict", "Dict"], DeclKind.struct_decl
    )
    var span_d = _require_std(
        dm, diag, ["collections", "span", "Span"], DeclKind.struct_decl
    )
    var orig_d = _require_std(
        dm, diag, ["origin", "Origin"], DeclKind.struct_decl
    )
    var tl_d = _require_std(
        dm, diag, ["builtin", "variadics", "TypeList"], DeclKind.struct_decl
    )
    var pl_d = _require_std(
        dm,
        diag,
        ["builtin", "variadics", "ParameterList"],
        DeclKind.struct_decl,
    )
    var vp_d = _require_std(
        dm, diag, ["builtin", "variadics", "VariadicPack"], DeclKind.struct_decl
    )

    # Also verify std.os.listdir & std.sys.exit via lit.unresolved_import bridge
    var listdir_d = _require_std(dm, diag, ["os", "listdir"], DeclKind.fn_decl)
    var exit_d = _require_std(dm, diag, ["sys", "exit"], DeclKind.fn_decl)
    _ = int_d
    _ = var_d
    _ = dict_d
    _ = span_d
    _ = orig_d
    _ = tl_d
    _ = pl_d
    _ = vp_d
    _ = listdir_d
    _ = exit_d

    # Verify Float64 -> SIMD KeyElement / Hashable / Equatable conformances!
    _ = dm.materialize_decl_body(diag, simd_d)
    var simd_confs = dm.arenas.conformances.conformances_for_target(simd_d)
    var saw_hashable = False
    var saw_equatable = False
    for ci in range(len(simd_confs)):
        var rec = dm.arenas.conformances.get(simd_confs[ci]).copy()
        var td = dm.arenas.traits.get(rec.spec.trait_ref).decl
        if td.is_valid():
            var tname = dm.arenas.interner.resolve_ref(
                dm.arenas.decls.get_entry(td).name_sym
            )
            if tname == "Hashable":
                saw_hashable = True
            elif tname == "Equatable":
                saw_equatable = True
    if not saw_hashable or not saw_equatable:
        raise Error("SIMD missing Hashable/Equatable conformance for Float64")

    # Verify Float64 alias_decl type_id resolves cleanly
    var f64_tid = dm.arenas.decls.get_signature(f64_d).type_id
    if not f64_tid.is_valid():
        raise Error("Float64 invalid signature TypeId")

    # Verify Tuple linear_error_msg_sym != 0 & unmaterialized methods remain < body
    if dm.arenas.decls.get_signature(tuple_d).linear_error_msg_sym == 0:
        raise Error("Tuple missing linear_error_msg_sym")
    _ = dm.materialize_decl_body(diag, list_d)
    var list_ch = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_body(list_d).child_decls
    )
    var checked_uninflated = False
    for ci in range(len(list_ch)):
        var cd = list_ch[ci]
        if (
            dm.arenas.decls.get_entry(cd).kind == DeclKind.fn_decl
            and dm.arenas.decls.get_entry(cd).resolvedness
            != DeclResolvedness.body
        ):
            checked_uninflated = True
            break
    if not checked_uninflated:
        raise Error("List methods were eagerly body-materialized")

    # Verify List.append ArgConvention (mut self, var elem)
    var checked_append = False
    var list_child_count = len(
        dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(list_d).child_decls
        )
    )
    for ci in range(list_child_count):
        var cd = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(list_d).child_decls
        )[ci]
        if (
            dm.arenas.interner.resolve_ref(
                dm.arenas.decls.get_entry(cd).name_sym
            )
            == "append"
        ):
            var fsig = dm.resolve_decl_signature(diag, cd)
            if case .fn_type(_, ap, _, _) = dm.arenas.types.get(
                fsig.type_id
            ).kind:
                var apv = dm.arenas.types.fn_param_slice_view(ap)
                if (
                    len(apv) == 2
                    and apv[0].convention == ArgConvention.mut
                    and apv[0].passing == PassingKind.pos_only
                    and apv[1].convention == ArgConvention.owned_var
                ):
                    checked_append = True
                    break
    if not checked_append:
        raise Error("List.append ArgConvention/PassingKind mismatch")

    # Verify Optional.or_else has where_constraints
    _ = dm.materialize_decl_body(diag, opt_d)
    var opt_child_count = len(
        dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(opt_d).child_decls
        )
    )
    var checked_or_else = False
    for ci in range(opt_child_count):
        var cd = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(opt_d).child_decls
        )[ci]
        if (
            dm.arenas.interner.resolve_ref(
                dm.arenas.decls.get_entry(cd).name_sym
            )
            == "or_else"
        ):
            var sig = dm.resolve_decl_signature(diag, cd)
            if len(dm.arenas.decls.constraints_view(sig.where_constraints)) > 0:
                checked_or_else = True
                break
    if not checked_or_else:
        raise Error("Optional.or_else missing where_constraints")

    print(
        "  PASS loader lazy std parity: 13/13 std decls + std.os.listdir +"
        " std.sys.exit + Float64/SIMD/Tuple/List/Optional checks"
    )


def _walk_smoke_dir(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    dir_path: String,
    mut file_count: Int,
    mut decl_count: Int,
) raises:
    var entries = listdir(dir_path)
    sort(entries)
    for i in range(len(entries)):
        var name = entries[i]
        if name.startswith(".") or name == "__pycache__":
            continue
        var full = join(dir_path, name)
        if isdir(full):
            _walk_smoke_dir(dm, diag, full, file_count, decl_count)
        elif isfile(full) and (name.endswith(".mojo") or name.endswith(".🔥")):
            var mod_id = dm.pg.top_level_module
            var fid = dm.files.open_file_from_disk(
                full, mod_id, dm.arenas.interner
            )
            var msym = dm.arenas.interner.intern(name)
            var fd = ScopeBuilder.index_file_module(
                dm,
                diag,
                fid,
                mod_id,
                msym,
                dm.pg.top_level_decl,
                dm.pg.top_level_scope,
            )
            var body = dm.arenas.decls.get_body(fd).copy()
            file_count += 1
            decl_count += len(dm.arenas.decls.decl_ids_view(body.child_decls))


def _check_external_source_smoke(label: String, src_root: String) raises:
    if not isdir(src_root):
        raise Error(t"missing external corpus root: {src_root}")
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    dm.pg.auto_import_dirs.append(src_root)
    if case .some(std_path) = find_default_std_mojoc_path():
        var std_hdr = detect_active_std_mojoc_header().value().copy()
        dm.pg.expected_mojo_version = std_hdr.mojo_version.copy()
        dm.pg.expected_mlir_checksum = std_hdr.mlir_checksum.copy()
        dm.pg.include_dirs.append(dirname(std_path))

    var file_count = 0
    var decl_count = 0
    _walk_smoke_dir(dm, diag, src_root, file_count, decl_count)
    if file_count == 0 or decl_count == 0:
        raise Error(t"{label}: indexed 0 files/decls")
    print(
        "  PASS ",
        label,
        " ScopeBuilder smoke: files=",
        file_count,
        " top_decls=",
        decl_count,
        sep="",
    )


def _check_max_gpu_host_lazy_resolution() raises:
    var mnist_lib = (
        "/Users/samuel/coding/mojo/mnist_mojo/.pixi/envs/default/lib/mojo"
    )
    if not isdir(mnist_lib):
        raise Error(t"missing mnist_mojo lib dir: {mnist_lib}")
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    var active_hdr = detect_active_std_mojoc_header().value().copy()
    dm.pg.auto_import_dirs.append(mnist_lib)
    dm.pg.has_explicit_checksum = True
    dm.pg.expected_mlir_checksum = active_hdr.mlir_checksum.copy()
    dm.pg.expected_mojo_version = MojoVersion.zero()

    var host_opt = dm.lookup_user_symbol_path(diag, "max", ["gpu", "host"])
    if not host_opt:
        raise Error(
            "lookup_user_symbol_path('max', ['gpu', 'host']) returned None"
        )
    var db_opt = dm.lookup_user_symbol_path(
        diag, "max", ["gpu", "host", "DeviceBuffer"]
    )
    if not db_opt:
        raise Error("failed to resolve max.gpu.host.DeviceBuffer")
    var dc_opt = dm.lookup_user_symbol_path(
        diag, "max", ["gpu", "host", "DeviceContext"]
    )
    if not dc_opt:
        raise Error("failed to resolve max.gpu.host.DeviceContext")
    if diag.committed_error_count() != 0:
        raise Error("unexpected diagnostics resolving max.gpu.host")
    print(
        "  PASS max.mojoc lazy resolution: max.gpu.host +"
        " DeviceBuffer + DeviceContext"
    )


def main() raises:
    var args = argv()
    _check_lazy_13_std_symbols_plus_os_sys()
    _check_max_gpu_host_lazy_resolution()
    for i in range(1, len(args)):
        var p = String(args[i])
        _check_external_source_smoke(p, p)
