"""Unit and real-stdlib integration tests for `mo_v4.resolve`."""

from std.collections import List, Optional
from std.testing import assert_equal, assert_false, assert_true
from std.time import perf_counter_ns

from _harness import TestRunner
from mo_v4.base import CancelToken, IndeterminateReason
from mo_v4.core_ir import CoreDeclKind
from mo_v4.mojoc_base import (
    BaseImageBuilder,
    FrozenBaseImage,
    find_default_std_mojoc_path,
    lower_mojoc_to_core_ir,
)
from mo_v4.resolve import (
    ModuleKind,
    PRELUDE_MODULE_NAME,
    QUERY_KIND_MODULE_SCOPE,
    ResolverContext,
    ScopeKind,
    is_internal_name,
    list_module_files,
    load_module_item_tree,
    lookup_member,
    module_scope,
    resolve_module_spec,
    resolve_path,
)
from mo_v4.query_db import QueryKey
from mo_v4.vfs import InMemoryFileSystem, VfsStore


def _build_std_base_image() raises -> FrozenBaseImage:
    var img_path = String("/tmp/mo_v4_test_resolve_std.moimg")
    try:
        return FrozenBaseImage.open(img_path)
    except:
        pass
    var std_path_opt = find_default_std_mojoc_path()
    assert_true(std_path_opt.__bool__())
    var core_mod = lower_mojoc_to_core_ir(std_path_opt.value())
    _ = BaseImageBuilder.write_atomic(
        core_mod,
        img_path,
        source_checksum=UInt64(0xCAFE_BABE_1234_5678),
    )
    return FrozenBaseImage.open(img_path)


def test_real_std_prelude_and_member_lookup() raises:
    var t0 = perf_counter_ns()
    var img = _build_std_base_image()
    var open_ms = (perf_counter_ns() - t0) // 1_000_000

    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/app.mojo", "def main():\n    pass\n")
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    var t1 = perf_counter_ns()
    var prel_res = module_scope(ctx, String(PRELUDE_MODULE_NAME))
    var prel_ms = (perf_counter_ns() - t1) // 1_000_000
    assert_true(prel_res.is_known())
    var prel = prel_res.unwrap()
    assert_equal(prel.kind, ScopeKind.PRELUDE)
    assert_true(prel.reexport_count() >= 50)

    # Required prelude symbols: Int, String, List, Bool, Optional, print.
    var int_hits = resolve_path(ctx, prel, "Int").unwrap()
    assert_true(len(int_hits) >= 1)
    assert_equal(Int(int_hits[0].decl_kind), Int(CoreDeclKind.ALIAS.code))

    var str_hits = resolve_path(ctx, prel, "String").unwrap()
    assert_true(len(str_hits) >= 1)
    assert_equal(Int(str_hits[0].decl_kind), Int(CoreDeclKind.STRUCT.code))

    var list_hits = resolve_path(ctx, prel, "List").unwrap()
    assert_true(len(list_hits) >= 1)
    assert_equal(Int(list_hits[0].decl_kind), Int(CoreDeclKind.STRUCT.code))

    var bool_hits = resolve_path(ctx, prel, "Bool").unwrap()
    assert_true(len(bool_hits) >= 1)
    assert_equal(Int(bool_hits[0].decl_kind), Int(CoreDeclKind.STRUCT.code))

    var opt_hits = resolve_path(ctx, prel, "Optional").unwrap()
    assert_true(len(opt_hits) >= 1)
    assert_equal(Int(opt_hits[0].decl_kind), Int(CoreDeclKind.STRUCT.code))

    var print_hits = resolve_path(ctx, prel, "print").unwrap()
    assert_true(len(print_hits) >= 1)
    assert_equal(Int(print_hits[0].decl_kind), Int(CoreDeclKind.FN.code))

    # Member lookup on real stdlib structs.
    var byte_len_hits = lookup_member(ctx, str_hits[0].decl_id, "byte_length").unwrap()
    assert_true(len(byte_len_hits) >= 1)
    assert_equal(Int(byte_len_hits[0].decl_kind), Int(CoreDeclKind.FN.code))

    var append_hits = lookup_member(ctx, list_hits[0].decl_id, "append").unwrap()
    assert_true(len(append_hits) >= 1)
    assert_equal(Int(append_hits[0].decl_kind), Int(CoreDeclKind.FN.code))

    # App source module automatically falls back to prelude.
    var app_scope = module_scope(ctx, "app").unwrap()
    var app_int = resolve_path(ctx, app_scope, "Int").unwrap()
    assert_true(len(app_int) >= 1)
    assert_equal(app_int[0].decl_id, int_hits[0].decl_id)

    # Direct base-module lookup & dotted path.
    var io_scope = module_scope(ctx, "std.io.io").unwrap()
    assert_equal(io_scope.kind, ScopeKind.BASE_MODULE)
    var io_print = resolve_path(ctx, io_scope, "print").unwrap()
    assert_true(len(io_print) >= 1)

    print(
        "  std_prelude open_ms=",
        open_ms,
        " prel_ms=",
        prel_ms,
        " reexports=",
        prel.reexport_count(),
        " print_overloads=",
        len(print_hits[0].overload_group),
    )


def test_source_packages_relative_imports_and_discovery() raises:
    var mem = InMemoryFileSystem(working_dir="/proj")
    mem.write_file(
        "/proj/pkg/__init__.mojo",
        "from . import sub\nfrom .alpha import Foo, _secret\nfrom .alpha import helper as pub_helper\n",
    )
    mem.write_file(
        "/proj/pkg/alpha.mojo",
        "struct Foo:\n    var x: Int\n    def get_x(self) -> Int:\n        return self.x\n\ndef helper() -> Int:\n    return 1\n\ndef _secret() -> Int:\n    return 99\n",
    )
    mem.write_file(
        "/proj/pkg/sub/__init__.mojo",
        "from ..alpha import Foo\nfrom .leaf import LeafVal\n",
    )
    mem.write_file(
        "/proj/pkg/sub/leaf.mojo",
        "from ..alpha import helper\ncomptime LeafVal: Int = 7\n",
    )
    mem.write_file(
        "/extra/ns/part_b.mojo",
        "def from_b():\n    pass\n",
    )
    mem.write_file(
        "/proj/ns/part_a.mojo",
        "def from_a():\n    pass\n",
    )
    mem.write_file(
        "/proj/main.mojo",
        "from pkg import Foo, pub_helper\nfrom pkg.sub import LeafVal\nimport pkg.sub as psub\nfrom pkg.alpha import *\n",
    )
    mem.write_file("/proj/notes.txt", "ignore me\n")
    mem.write_file("/proj/.hidden/skip.mojo", "def nope():\n    pass\n")

    var roots = List[String]()
    roots.append("/proj")
    roots.append("/extra")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        include_roots=roots^,
        working_dir="/proj",
    )

    # Deterministic sorted discovery ignores hidden dirs and non-.mojo files.
    var files = list_module_files(ctx, "/proj")
    assert_equal(len(files), 6)
    assert_equal(files[0], "/proj/main.mojo")
    assert_equal(files[1], "/proj/ns/part_a.mojo")
    assert_equal(files[2], "/proj/pkg/__init__.mojo")
    assert_equal(files[3], "/proj/pkg/alpha.mojo")
    assert_equal(files[4], "/proj/pkg/sub/__init__.mojo")
    assert_equal(files[5], "/proj/pkg/sub/leaf.mojo")

    # Package classification & namespace portion merging across -I roots.
    var pkg_spec = resolve_module_spec(
        ctx.state.vfs, "pkg", ctx.state.include_roots, "/proj"
    )
    assert_true(pkg_spec.__bool__())
    assert_equal(pkg_spec.value().kind, ModuleKind.SOURCE_PACKAGE)

    var ns_spec = resolve_module_spec(
        ctx.state.vfs, "ns", ctx.state.include_roots, "/proj"
    )
    assert_true(ns_spec.__bool__())
    assert_equal(ns_spec.value().kind, ModuleKind.SOURCE_DIR)

    var ns_b = resolve_module_spec(
        ctx.state.vfs, "ns.part_b", ctx.state.include_roots, "/proj"
    )
    assert_true(ns_b.__bool__())
    assert_equal(ns_b.value().path, "/extra/ns/part_b.mojo")

    # __init__.mojo re-exports & `from . import sub` without false cycles.
    var pkg_scope = module_scope(ctx, "pkg").unwrap()
    assert_true(pkg_scope.is_package)
    var pkg_foo = resolve_path(ctx, pkg_scope, "Foo").unwrap()
    assert_equal(len(pkg_foo), 1)
    var pkg_pub_helper = resolve_path(ctx, pkg_scope, "pub_helper").unwrap()
    assert_equal(len(pkg_pub_helper), 1)

    # `..alpha` relative import from nested subpackage `pkg.sub`.
    var sub_scope = module_scope(ctx, "pkg.sub").unwrap()
    var sub_foo = resolve_path(ctx, sub_scope, "Foo").unwrap()
    assert_equal(len(sub_foo), 1)
    assert_equal(sub_foo[0].decl_id, pkg_foo[0].decl_id)
    var sub_leaf = resolve_path(ctx, sub_scope, "LeafVal").unwrap()
    assert_equal(len(sub_leaf), 1)

    # Main imports + dotted path through aliased module + wildcard filters `_secret`.
    var main_scope = module_scope(ctx, "main").unwrap()
    assert_equal(len(resolve_path(ctx, main_scope, "Foo").unwrap()), 1)
    assert_equal(len(resolve_path(ctx, main_scope, "pub_helper").unwrap()), 1)
    assert_equal(len(resolve_path(ctx, main_scope, "LeafVal").unwrap()), 1)
    assert_equal(len(resolve_path(ctx, main_scope, "psub.LeafVal").unwrap()), 1)
    assert_equal(len(resolve_path(ctx, main_scope, "_secret").unwrap()), 0)
    assert_true(is_internal_name("_secret"))
    assert_false(is_internal_name("helper"))

    # Missing module returns Indeterminate(UNRESOLVED_IMPORT).
    var missing = module_scope(ctx, "no.such.module")
    assert_true(missing.is_indeterminate())
    assert_equal(missing.reason, IndeterminateReason.UNRESOLVED_IMPORT)


def test_overloads_and_source_member_lookup() raises:
    var mem = InMemoryFileSystem(working_dir="/ov")
    mem.write_file(
        "/ov/mods.mojo",
        (
            "def compute(x: Int) -> Int:\n"
            "    return x\n\n"
            "def compute(x: Int, y: Int) -> Int:\n"
            "    return x + y\n\n"
            "def compute(x: String) -> Int:\n"
            "    return 0\n\n"
            "struct Point:\n"
            "    var x: Int\n"
            "    var y: Int\n"
            "    def norm(self) -> Int:\n"
            "        return self.x\n"
            "    def norm(self, scale: Int) -> Int:\n"
            "        return self.x * scale\n\n"
            "__extension Point:\n"
            "    def shifted(self) -> Int:\n"
            "        return self.x + 1\n"
        ),
    )
    var roots = List[String]()
    roots.append("/ov")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        include_roots=roots^,
        working_dir="/ov",
    )

    var sc = module_scope(ctx, "mods").unwrap()
    var comp = resolve_path(ctx, sc, "compute").unwrap()
    assert_equal(len(comp), 3)
    assert_equal(len(comp[0].overload_group), 3)
    assert_true(comp[0].has_overloads())
    assert_true(comp[0].decl_id != comp[1].decl_id)
    assert_true(comp[1].decl_id != comp[2].decl_id)

    var pt = resolve_path(ctx, sc, "Point").unwrap()
    assert_equal(len(pt), 1)
    assert_equal(Int(pt[0].decl_kind), Int(CoreDeclKind.STRUCT.code))

    var x_field = lookup_member(ctx, pt[0].decl_id, "x").unwrap()
    assert_equal(len(x_field), 1)

    var norm_hits = lookup_member(ctx, pt[0].decl_id, "norm").unwrap()
    assert_equal(len(norm_hits), 2)
    assert_equal(len(norm_hits[0].overload_group), 2)

    var shifted_hits = lookup_member(ctx, pt[0].decl_id, "shifted").unwrap()
    assert_equal(len(shifted_hits), 1)
    assert_equal(Int(shifted_hits[0].decl_kind), Int(CoreDeclKind.FN.code))


def test_low_edit_early_cutoff_and_high_durability_skip() raises:
    var img = _build_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/inc")
    var a_v1 = "def api(x: Int) -> Int:\n    return x + 1\n"
    var a_body_edit = (
        "# harmless comment added\n"
        "def api(x: Int) -> Int:\n"
        "    var y = x + 42\n"
        "    return y\n"
    )
    var a_header_edit = (
        "def api(x: Int) -> Int:\n"
        "    return x + 42\n\n"
        "def brand_new() -> Int:\n"
        "    return 7\n"
    )
    var b_src = "from a import api\n\ndef caller() -> Int:\n    return api(1)\n"
    mem.write_file("/inc/a.mojo", a_v1)
    mem.write_file("/inc/b.mojo", b_src)

    var roots = List[String]()
    roots.append("/inc")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/inc",
    )

    var fid_a = ctx.open_overlay("/inc/a.mojo", a_v1)
    var sc_b1 = module_scope(ctx, "b").unwrap()
    assert_equal(len(resolve_path(ctx, sc_b1, "Int").unwrap()), 1)
    assert_equal(len(resolve_path(ctx, sc_b1, "api").unwrap()), 1)

    var mod_a_id = ctx.state._intern_mod_name("a")
    var mod_b_id = ctx.state._intern_mod_name("b")
    var key_a = UInt64(mod_a_id)
    var key_b = UInt64(mod_b_id)

    var qk_a = QueryKey.make(QUERY_KIND_MODULE_SCOPE, key_a, 0)
    var qk_b = QueryKey.make(QUERY_KIND_MODULE_SCOPE, key_b, 0)
    var computes_a_before = ctx.db.key_compute_count(qk_a)
    var computes_b_before = ctx.db.key_compute_count(qk_b)
    var cutoffs_before = ctx.db.stats.early_cutoff_count
    var skips_before = ctx.db.stats.skip_by_durability_count

    # LOW edit strictly inside body + comment above -> early cutoff!
    assert_true(ctx.update_overlay(fid_a, a_body_edit))
    var it_after = load_module_item_tree(ctx, fid_a).unwrap()
    assert_equal(len(it_after.items), 1)
    var sc_b2 = module_scope(ctx, "b").unwrap()
    assert_equal(len(resolve_path(ctx, sc_b2, "api").unwrap()), 1)
    assert_equal(len(resolve_path(ctx, sc_b2, "Int").unwrap()), 1)

    assert_true(ctx.db.stats.early_cutoff_count > cutoffs_before)
    assert_equal(ctx.db.key_compute_count(qk_a), computes_a_before)
    assert_equal(ctx.db.key_compute_count(qk_b), computes_b_before)
    assert_true(ctx.db.stats.skip_by_durability_count > skips_before)

    # Header edit adding `brand_new` -> `a`'s scope recomputes and exposes it.
    assert_true(ctx.update_overlay(fid_a, a_header_edit))
    var sc_a3 = module_scope(ctx, "a").unwrap()
    assert_equal(len(resolve_path(ctx, sc_a3, "brand_new").unwrap()), 1)
    assert_true(ctx.db.key_compute_count(qk_a) > computes_a_before)


def test_import_cycle_detection_and_cancellation() raises:
    var mem = InMemoryFileSystem(working_dir="/cyc")
    mem.write_file("/cyc/cyc_a.mojo", "from cyc_b import B\nstruct A:\n    pass\n")
    mem.write_file("/cyc/cyc_b.mojo", "from cyc_a import A\nstruct B:\n    pass\n")
    mem.write_file("/cyc/c1.mojo", "import c2\n")
    mem.write_file("/cyc/c2.mojo", "import c3\n")
    mem.write_file("/cyc/c3.mojo", "import c1\n")

    var roots = List[String]()
    roots.append("/cyc")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        include_roots=roots^,
        working_dir="/cyc",
    )

    var r2 = module_scope(ctx, "cyc_a")
    assert_true(r2.is_indeterminate())
    assert_equal(r2.reason, IndeterminateReason.CYCLE)
    assert_true(ctx.db.stats.cycle_count >= 1)
    assert_true(ctx.db.diagnostics.error_count() >= 1)

    var r3 = module_scope(ctx, "c1")
    assert_true(r3.is_indeterminate())
    assert_equal(r3.reason, IndeterminateReason.CYCLE)

    # Cancellation token checked at query boundary.
    var tok = CancelToken.new()
    tok.cancel()
    ctx.set_cancel_token(tok)
    var rc = module_scope(ctx, "cyc_b")
    assert_true(rc.is_indeterminate())
    assert_equal(rc.reason, IndeterminateReason.CANCELLED)


def main() raises:
    var runner = TestRunner("resolve")
    runner.run(
        "test_real_std_prelude_and_member_lookup",
        test_real_std_prelude_and_member_lookup,
    )
    runner.run(
        "test_source_packages_relative_imports_and_discovery",
        test_source_packages_relative_imports_and_discovery,
    )
    runner.run(
        "test_overloads_and_source_member_lookup",
        test_overloads_and_source_member_lookup,
    )
    runner.run(
        "test_low_edit_early_cutoff_and_high_durability_skip",
        test_low_edit_early_cutoff_and_high_durability_skip,
    )
    runner.run(
        "test_import_cycle_detection_and_cancellation",
        test_import_cycle_detection_and_cancellation,
    )
    runner.finish()
