"""Unit and real-stdlib integration tests for `mo_v4.resolve`."""

from std.collections import Dict, List, Optional
from std.testing import assert_equal, assert_false, assert_true
from std.time import perf_counter_ns

from _harness import TestRunner
from mo_v4.base import CancelToken, INVALID_RAW_ID, IndeterminateReason
from mo_v4.core_ir import (
    CoreDeclKind,
    IMPORT_FLAG_NESTED,
    IMPORT_FLAG_PRIVATE,
    IMPORT_FLAG_WILDCARD,
)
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
    diagnose_module_lookup,
    is_internal_name,
    list_module_files,
    load_module_item_tree,
    lookup_in_module_scope,
    lookup_member,
    lookup_module_wildcard_exports,
    module_scope,
    resolve_export_in_module,
    resolve_module_spec,
    resolve_path,
)
from mo_v4.query_db import QueryKey
from mo_v4.vfs import Durability, InMemoryFileSystem, VfsStore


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

    # Deprecated local comptime aliases in std/prelude/__init__.mojo resolve,
    # while their `_`-prefixed source imports must NOT leak into std.prelude.
    assert_true(len(resolve_path(ctx, prel, "OpaquePointer").unwrap()) >= 1)
    assert_true(len(resolve_path(ctx, prel, "MutOpaquePointer").unwrap()) >= 1)
    assert_true(len(resolve_path(ctx, prel, "ImmOpaquePointer").unwrap()) >= 1)
    assert_true(len(resolve_path(ctx, prel, "alloc").unwrap()) >= 1)
    assert_equal(len(resolve_path(ctx, prel, "_OpaquePointer").unwrap()), 0)
    assert_equal(len(resolve_path(ctx, prel, "_MutOpaquePointer").unwrap()), 0)
    assert_equal(len(resolve_path(ctx, prel, "_ImmOpaquePointer").unwrap()), 0)
    assert_equal(len(resolve_path(ctx, prel, "_alloc").unwrap()), 0)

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


def test_std_package_reexports_and_internal_visibility() raises:
    var img = _build_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/reex")
    mem.write_file(
        "/reex/consumer.mojo",
        (
            "from std.reflection import SourceLocation, call_location, reflect\n"
            "from std.sys import CompilationTarget, size_of, is_gpu\n"
            "from std.memory import ArcPointer, MutOpaquePointer, Pointer\n"
            "from std.ffi import CStringSpan, _Global, __fn_type_is_cabi\n"
            "from std.collections import OptionalReg, BitSet\n"
            "from std.math import isnan, align_up\n"
            "from std.os import path, abort, getenv\n"
            "from std.utils import Variant\n"
            "from std.pathlib import Path\n"
            "from std.compile import CompiledFunctionInfo, compile_info\n"
            "from std.atomic import Atomic\n"
            "from std.time import monotonic\n"
            "from std.bit import count_trailing_zeros\n"
            "from std.iter import downcast\n"
            "from std.algorithm import vectorize, map, tile, unswitch\n"
            "from std.algorithm.functional import vectorize as fn_vectorize\n"
            "from std.collections.string import BytesIter, CodepointsIter, GraphemeSliceIter\n"
            "from std.collections.string.string_span import CodepointSliceIter, GraphemeIndicesIter\n"
            "from std.math.fast import exp_approx_f32\n"
            "from std.utils.index import StaticTuple\n"
            "from std.ffi import stdPathLike as ffiPathLike\n"
            "from std.sys._epoll import aarch64_epoll_event, x86_64_epoll_event\n"
            "from std.testing.prop.strategy import *\n"
        ),
    )
    mem.write_file(
        "/reex/priv_src.mojo",
        (
            "comptime _InternalAlias = Int\n"
            "def _internal_fn() -> Int:\n"
            "    return 1\n"
            "def public_fn() -> Int:\n"
            "    return _internal_fn()\n"
        ),
    )
    mem.write_file(
        "/reex/priv_imp.mojo",
        "from priv_src import _InternalAlias, _internal_fn\n",
    )
    mem.write_file(
        "/reex/priv_star.mojo",
        "from priv_src import *\n",
    )
    var roots = List[String]()
    roots.append("/reex")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/reex",
    )

    var errs_before = ctx.db.diagnostics.error_count()
    var cs = module_scope(ctx, "consumer").unwrap()
    assert_equal(ctx.db.diagnostics.error_count(), errs_before)

    var names = List[String]()
    names.append("SourceLocation")
    names.append("call_location")
    names.append("reflect")
    names.append("CompilationTarget")
    names.append("size_of")
    names.append("is_gpu")
    names.append("ArcPointer")
    names.append("MutOpaquePointer")
    names.append("Pointer")
    names.append("CStringSpan")
    names.append("_Global")
    names.append("__fn_type_is_cabi")
    names.append("OptionalReg")
    names.append("BitSet")
    names.append("isnan")
    names.append("align_up")
    names.append("path")
    names.append("abort")
    names.append("getenv")
    names.append("Variant")
    names.append("Path")
    names.append("CompiledFunctionInfo")
    names.append("compile_info")
    names.append("Atomic")
    names.append("monotonic")
    names.append("count_trailing_zeros")
    names.append("downcast")
    names.append("vectorize")
    names.append("map")
    names.append("tile")
    names.append("unswitch")
    names.append("fn_vectorize")
    names.append("BytesIter")
    names.append("CodepointsIter")
    names.append("GraphemeSliceIter")
    names.append("CodepointSliceIter")
    names.append("GraphemeIndicesIter")
    names.append("exp_approx_f32")
    names.append("StaticTuple")
    names.append("ffiPathLike")
    names.append("aarch64_epoll_event")
    names.append("x86_64_epoll_event")
    for i in range(len(names)):
        var hits = resolve_path(ctx, cs, names[i]).unwrap()
        assert_true(len(hits) >= 1, String("expected resolved symbol: ", names[i]))

    # `std.reflection.reflect` must resolve to the alias, not the submodule stub.
    var refl_hits = resolve_path(ctx, cs, "reflect").unwrap()
    assert_equal(Int(refl_hits[0].decl_kind), Int(CoreDeclKind.ALIAS.code))

    # `std.os.path` must resolve to a module stub.
    var path_hits = resolve_path(ctx, cs, "path").unwrap()
    assert_equal(Int(path_hits[0].decl_kind), Int(CoreDeclKind.MODULE.code))

    # `BASE_MODULE` supports lexical prelude fallback (e.g. `std.sys.info`),
    # while `lookup_exported` does not leak prelude names.
    var info_scope = module_scope(ctx, "std.sys.info").unwrap()
    assert_true(len(resolve_path(ctx, info_scope, "String").unwrap()) >= 1)
    assert_true(len(resolve_path(ctx, info_scope, "StaticString").unwrap()) >= 1)
    var str_sym = ctx.intern_sym("String")
    assert_false(info_scope.lookup_exported(str_sym, False, "String").__bool__())

    # Internal `_foo` symbols: visible explicitly and in same module, excluded from `*`.
    var ps = module_scope(ctx, "priv_src").unwrap()
    assert_equal(len(resolve_path(ctx, ps, "_InternalAlias").unwrap()), 1)
    assert_equal(len(resolve_path(ctx, ps, "_internal_fn").unwrap()), 1)
    var pi = module_scope(ctx, "priv_imp").unwrap()
    assert_equal(len(resolve_path(ctx, pi, "_InternalAlias").unwrap()), 1)
    assert_equal(len(resolve_path(ctx, pi, "_internal_fn").unwrap()), 1)
    var pstar = module_scope(ctx, "priv_star").unwrap()
    assert_equal(len(resolve_path(ctx, pstar, "public_fn").unwrap()), 1)
    assert_equal(len(resolve_path(ctx, pstar, "_InternalAlias").unwrap()), 0)
    assert_equal(len(resolve_path(ctx, pstar, "_internal_fn").unwrap()), 0)


def test_import_cycle_detection_and_cancellation() raises:
    var mem = InMemoryFileSystem(working_dir="/cyc")
    # Legal mutual module imports (matching upstream Mojo 1.3.0):
    mem.write_file("/cyc/cyc_a.mojo", "from cyc_b import B\nstruct A:\n    pass\n")
    mem.write_file("/cyc/cyc_b.mojo", "from cyc_a import A\nstruct B:\n    pass\n")
    mem.write_file("/cyc/c1.mojo", "import c2\n")
    mem.write_file("/cyc/c2.mojo", "import c3\n")
    mem.write_file("/cyc/c3.mojo", "import c1\n")
    mem.write_file("/cyc/wa.mojo", "from wb import *\nstruct WA:\n    pass\n")
    mem.write_file("/cyc/wb.mojo", "from wa import *\nstruct WB:\n    pass\n")
    # Genuine re-export cycle (neither module defines Z):
    mem.write_file("/cyc/rx_a.mojo", "from rx_b import Z\n")
    mem.write_file("/cyc/rx_b.mojo", "from rx_a import Z\n")

    var roots = List[String]()
    roots.append("/cyc")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        include_roots=roots^,
        working_dir="/cyc",
    )

    # Mutual imports & mutual wildcards must resolve cleanly with zero cycle errors.
    var sa = module_scope(ctx, "cyc_a")
    assert_true(sa.is_known())
    assert_equal(len(resolve_path(ctx, sa.unwrap(), "B").unwrap()), 1)
    assert_equal(len(resolve_path(ctx, sa.unwrap(), "A").unwrap()), 1)
    assert_true(module_scope(ctx, "c1").is_known())
    var swa = module_scope(ctx, "wa")
    assert_true(swa.is_known())
    assert_equal(len(resolve_path(ctx, swa.unwrap(), "WB").unwrap()), 1)
    assert_equal(ctx.db.diagnostics.error_count(), 0)

    # Genuine re-export cycle must be caught as Indeterminate(CYCLE).
    var rx = module_scope(ctx, "rx_a")
    assert_true(rx.is_indeterminate())
    assert_equal(rx.reason, IndeterminateReason.CYCLE)
    assert_true(ctx.db.stats.cycle_count >= 1)
    assert_true(ctx.db.diagnostics.error_count() >= 1)

    # Cancellation token checked at query boundary.
    var tok = CancelToken.new()
    tok.cancel()
    ctx.set_cancel_token(tok)
    var rc = module_scope(ctx, "cyc_b")
    assert_true(rc.is_indeterminate())
    assert_equal(rc.reason, IndeterminateReason.CANCELLED)


def test_all_std_reexports_resolve_in_base_image() raises:
    var img = _build_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/reex_all")
    var roots = List[String]()
    roots.append("/reex_all")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/reex_all",
    )

    var pkgs = List[String]()
    pkgs.append("std._gpu")
    pkgs.append("std._gpu.primitives")
    pkgs.append("std._plugin")
    pkgs.append("std._plugin.cuda")
    pkgs.append("std._plugin.hip")
    pkgs.append("std._plugin.metal")
    pkgs.append("std.algorithm")
    pkgs.append("std.algorithm.backend")
    pkgs.append("std.algorithm.backend.cpu")
    pkgs.append("std.algorithm.functional")
    pkgs.append("std.atomic")
    pkgs.append("std.base64")
    pkgs.append("std.benchmark")
    pkgs.append("std.bit")
    pkgs.append("std.collections")
    pkgs.append("std.collections.string")
    pkgs.append("std.collections.string.string_span")
    pkgs.append("std.compile")
    pkgs.append("std.complex")
    pkgs.append("std.documentation")
    pkgs.append("std.experimental.net.blocking")
    pkgs.append("std.experimental.net.blocking.tcp")
    pkgs.append("std.experimental.sync")
    pkgs.append("std.ffi")
    pkgs.append("std.format")
    pkgs.append("std.hash")
    pkgs.append("std.io")
    pkgs.append("std.iter")
    pkgs.append("std.itertools")
    pkgs.append("std.logger")
    pkgs.append("std.math")
    pkgs.append("std.math.fast")
    pkgs.append("std.memory")
    pkgs.append("std.net")
    pkgs.append("std.os")
    pkgs.append("std.os.path")
    pkgs.append("std.pathlib")
    pkgs.append("std.pwd")
    pkgs.append("std.python")
    pkgs.append("std.random")
    pkgs.append("std.reflection")
    pkgs.append("std.runtime")
    pkgs.append("std.stat")
    pkgs.append("std.subprocess")
    pkgs.append("std.sys")
    pkgs.append("std.sys._epoll")
    pkgs.append("std.tempfile")
    pkgs.append("std.testing")
    pkgs.append("std.testing.prop")
    pkgs.append("std.testing.prop.strategy")
    pkgs.append("std.time")
    pkgs.append("std.traits")
    pkgs.append("std.utils")
    pkgs.append("std.utils.index")

    var mods_span = img.modules()
    var mod_id_by_fq = Dict[String, UInt32]()
    for mi in range(len(mods_span)):
        var mq = String(img.get_str(mods_span[mi].qualified_name_sym))
        mod_id_by_fq[mq] = mods_span[mi].module_id

    var checked = 0
    var wildcards_checked = 0
    var missing = List[String]()
    for i in range(len(pkgs)):
        var pkg = pkgs[i]
        var sc_res = module_scope(ctx, pkg)
        if not sc_res.is_known():
            missing.append(String("PKG:", pkg))
            continue
        var sc = sc_res.unwrap()
        var mids = List[UInt32]()
        if case .some(mid) = mod_id_by_fq.find(pkg):
            mids.append(mid)
        if case .some(init_mid) = mod_id_by_fq.find(String(pkg, ".__init__")):
            mids.append(init_mid)
        for m_idx in range(len(mids)):
            var imps = img.imports_for_module(mids[m_idx])
            for j in range(len(imps)):
                var irec = imps[j]
                if (
                    (irec.flags & IMPORT_FLAG_NESTED) != UInt16(0)
                    or (irec.flags & IMPORT_FLAG_PRIVATE) != UInt16(0)
                ):
                    continue
                var src_mod = String(img.get_str(irec.source_module_sym))
                var src_name = String(img.get_str(irec.source_name_sym))
                var exp = String(img.get_str(irec.export_name_sym))
                if src_mod == "std" and exp == "std":
                    continue
                if (irec.flags & IMPORT_FLAG_WILDCARD) != UInt16(0) or src_name == "*":
                    wildcards_checked += 1
                    var wc_res = lookup_module_wildcard_exports(ctx, pkg)
                    assert_true(wc_res.is_known(), String("wildcard known for ", pkg))
                    var wc_syms = wc_res.unwrap()
                    assert_true(len(wc_syms) > 0, String("non-empty wildcard for ", pkg))
                    for wi in range(len(wc_syms)):
                        var wnm = ctx.state.sym_interner.resolve(wc_syms[wi].name)
                        assert_false(
                            is_internal_name(wnm),
                            String("wildcard leaked internal symbol ", pkg, ".", wnm),
                        )
                    continue
                if exp.byte_length() == 0:
                    continue
                checked += 1
                var exp_res = resolve_export_in_module(ctx, pkg, exp)
                var hits_res = resolve_path(ctx, sc, exp)
                if (
                    (not exp_res.is_known() or len(exp_res.unwrap()) == 0)
                    or (not hits_res.is_known() or len(hits_res.unwrap()) == 0)
                ):
                    missing.append(String(pkg, ".", exp))
    assert_true(
        checked >= 500,
        String("expected >= 500 lowered imports on 54 std modules, got ", checked),
    )
    assert_true(
        wildcards_checked >= 3,
        String("expected >= 3 wildcard imports, got ", wildcards_checked),
    )

    # Also verify imports across ALL modules recorded in std.mojoc.
    var checked_all = 0
    var missing_all = List[String]()
    for mi in range(len(mods_span)):
        var m = mods_span[mi]
        var mq = String(img.get_str(m.qualified_name_sym))
        var target_fq = mq
        if mq.endswith(".__init__"):
            target_fq = String(mq[byte = 0 : mq.byte_length() - 9])
        var imps = img.imports_for_module(m.module_id)
        for j in range(len(imps)):
            var irec = imps[j]
            if (
                (irec.flags & IMPORT_FLAG_NESTED) != UInt16(0)
                or (irec.flags & IMPORT_FLAG_PRIVATE) != UInt16(0)
                or (irec.flags & IMPORT_FLAG_WILDCARD) != UInt16(0)
            ):
                continue
            var src_mod = String(img.get_str(irec.source_module_sym))
            var src_name = String(img.get_str(irec.source_name_sym))
            var exp = String(img.get_str(irec.export_name_sym))
            if src_name == "*" or (src_mod == "std" and exp == "std"):
                continue
            if exp.byte_length() == 0:
                continue
            if target_fq == String(PRELUDE_MODULE_NAME) and is_internal_name(exp):
                continue
            checked_all += 1
            var exp_res = resolve_export_in_module(ctx, target_fq, exp)
            if not exp_res.is_known() or len(exp_res.unwrap()) == 0:
                missing_all.append(String(target_fq, ".", exp))

    if len(missing) > 0:
        var msg = String("Unresolved std re-exports (")
        msg.write(len(missing), "): ")
        for k in range(len(missing)):
            if k > 0:
                msg.write(", ")
            msg.write(missing[k])
        print("  ", msg)
    if len(missing_all) > 0:
        var msg_all = String("Unresolved all-module std imports (")
        msg_all.write(len(missing_all), "): ")
        var cap = len(missing_all) if len(missing_all) < 25 else 25
        for k in range(cap):
            if k > 0:
                msg_all.write(", ")
            msg_all.write(missing_all[k])
        print("  ", msg_all)
    assert_equal(len(missing), 0)
    assert_equal(len(missing_all), 0)
    print(
        "  std_image_imports checked_54=",
        checked,
        " wildcards=",
        wildcards_checked,
        " packages=",
        len(pkgs),
        " checked_all=",
        checked_all,
        " missing_all=",
        len(missing_all),
        " total_img_imports=",
        img.import_count(),
    )


def test_vfs_change_epoch_and_fast_cache_invalidation() raises:
    var mem = InMemoryFileSystem(working_dir="/ep")
    var v1 = (
        "struct Box:\n"
        "    var x: Int\n\n"
        "def foo() -> Int:\n"
        "    return 1\n"
    )
    var v2 = (
        "struct Box:\n"
        "    var y: Int\n\n"
        "def foo() -> Int:\n"
        "    return 1\n\n"
        "def bar() -> Int:\n"
        "    return 2\n"
    )
    mem.write_file("/ep/mod.mojo", v1)
    var vfs = VfsStore.in_memory(mem^)
    var e0 = vfs.change_epoch()
    var fid = vfs.file_id_for_path("/ep/mod.mojo")
    var e1 = vfs.change_epoch()
    assert_true(e1 > e0)
    # Existing path lookup does not allocate or bump change_epoch.
    assert_equal(vfs.file_id_for_path("/ep/mod.mojo"), fid)
    assert_equal(vfs.change_epoch(), e1)
    # Every mutating VFS operation advances change_epoch monotonically.
    _ = vfs.open_overlay("/ep/mod.mojo", v1)
    var e2 = vfs.change_epoch()
    assert_true(e2 > e1)
    assert_true(vfs.update_overlay(fid, v2))
    var e3 = vfs.change_epoch()
    assert_true(e3 > e2)
    vfs.set_durability(fid, Durability.MEDIUM)
    var e4 = vfs.change_epoch()
    assert_true(e4 > e3)
    vfs.close_overlay(fid)
    var e5 = vfs.change_epoch()
    assert_true(e5 > e4)
    vfs.invalidate(fid)
    var e6 = vfs.change_epoch()
    assert_true(e6 > e5)

    # Verify _sync_all_tracked_files watermark + fast warm-hit invalidation
    # when mutating directly via `ctx.state.vfs.update_overlay`.
    var mem2 = InMemoryFileSystem(working_dir="/ep2")
    mem2.write_file("/ep2/mod.mojo", v1)
    var roots = List[String]()
    roots.append("/ep2")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem2^),
        include_roots=roots^,
        working_dir="/ep2",
    )
    var fid2 = ctx.open_overlay("/ep2/mod.mojo", v1)
    var sc1 = module_scope(ctx, "mod").unwrap()
    var foo1 = resolve_path(ctx, sc1, "foo").unwrap()
    var foo1_warm = resolve_path(ctx, sc1, "foo").unwrap()
    assert_equal(len(foo1), 1)
    assert_equal(len(foo1_warm), 1)
    assert_equal(foo1[0].decl_id, foo1_warm[0].decl_id)
    assert_equal(len(resolve_path(ctx, sc1, "bar").unwrap()), 0)

    var box1 = resolve_path(ctx, sc1, "Box").unwrap()
    assert_equal(len(box1), 1)
    assert_equal(len(lookup_member(ctx, box1[0].decl_id, "x").unwrap()), 1)
    assert_equal(len(lookup_member(ctx, box1[0].decl_id, "x").unwrap()), 1)
    assert_equal(ctx.state._last_synced_vfs_epoch, ctx.state.vfs.change_epoch())
    assert_true(len(ctx.state._fast_resolve_keys) >= 2)
    assert_true(len(ctx.state._fast_member_keys) >= 1)

    var prev_epoch = ctx.state.vfs.change_epoch()
    var prev_rev = ctx.db.revision.value
    assert_true(ctx.state.vfs.update_overlay(fid2, v2))
    assert_true(ctx.state.vfs.change_epoch() > prev_epoch)

    var sc2 = module_scope(ctx, "mod").unwrap()
    assert_true(ctx.db.revision.value > prev_rev)
    assert_equal(len(resolve_path(ctx, sc2, "bar").unwrap()), 1)
    var box2 = resolve_path(ctx, sc2, "Box").unwrap()
    assert_equal(len(box2), 1)
    assert_equal(len(lookup_member(ctx, box2[0].decl_id, "x").unwrap()), 0)
    assert_equal(len(lookup_member(ctx, box2[0].decl_id, "y").unwrap()), 1)

    # debug_reverify bypasses fast warm-hit shortcut cleanly.
    ctx.db.debug_reverify = True
    assert_equal(len(resolve_path(ctx, sc2, "bar").unwrap()), 1)
    assert_equal(len(lookup_member(ctx, box2[0].decl_id, "y").unwrap()), 1)
    ctx.db.debug_reverify = False


def test_zero_copy_lookup_apis() raises:
    var mem = InMemoryFileSystem(working_dir="/zc")
    mem.write_file(
        "/zc/lib.mojo",
        (
            "struct Widget:\n"
            "    var v: Int\n\n"
            "def pub_fn(x: Int) -> Int:\n"
            "    return x\n\n"
            "def pub_fn(x: Int, y: Int) -> Int:\n"
            "    return x + y\n\n"
            "def _priv_fn() -> Int:\n"
            "    return 9\n"
        ),
    )
    mem.write_file(
        "/zc/pkg/__init__.mojo",
        "from lib import Widget, pub_fn\nfrom lib import _priv_fn\ndef pkg_local() -> Int:\n    return 1\ndef _pkg_priv() -> Int:\n    return 2\n",
    )
    var roots = List[String]()
    roots.append("/zc")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        include_roots=roots^,
        working_dir="/zc",
    )

    # Tier-2 `resolve_export_in_module`: cold miss then fast warm hit, without building full ModuleScope.
    var exp_w1 = resolve_export_in_module(ctx, "lib", "Widget").unwrap()
    assert_equal(len(exp_w1), 1)
    assert_equal(Int(exp_w1[0].decl_kind), Int(CoreDeclKind.STRUCT.code))
    var exp_fn = resolve_export_in_module(ctx, "lib", "pub_fn").unwrap()
    assert_equal(len(exp_fn), 2)
    assert_equal(len(resolve_export_in_module(ctx, "lib", "no_such").unwrap()), 0)
    assert_true(resolve_export_in_module(ctx, "missing_mod", "X").is_indeterminate())
    assert_true(len(ctx.state._fast_export_keys) >= 2)
    var lib_id = ctx.state._intern_mod_name("lib")
    assert_false(lib_id in ctx.state._module_scopes)

    # `resolve_export_in_module` matches warm hit and `debug_reverify=True`.
    var exp_w2 = resolve_export_in_module(ctx, "lib", "Widget").unwrap()
    assert_equal(len(exp_w2), 1)
    assert_equal(exp_w2[0].decl_id, exp_w1[0].decl_id)
    ctx.db.debug_reverify = True
    var exp_w3 = resolve_export_in_module(ctx, "lib", "Widget").unwrap()
    assert_equal(len(exp_w3), 1)
    assert_equal(exp_w3[0].decl_id, exp_w1[0].decl_id)
    ctx.db.debug_reverify = False

    # `lookup_in_module_scope` checks exported/wildcard/include_local without copying ModuleScope.
    var sc_w = lookup_in_module_scope(ctx, "pkg", "Widget").unwrap()
    assert_equal(len(sc_w), 1)
    assert_equal(sc_w[0].decl_id, exp_w1[0].decl_id)
    assert_equal(len(lookup_in_module_scope(ctx, "pkg", "_pkg_priv", include_local=False, is_wildcard=True).unwrap()), 0)
    assert_equal(len(lookup_in_module_scope(ctx, "pkg", "_pkg_priv", include_local=False, is_wildcard=False).unwrap()), 1)
    assert_equal(len(lookup_in_module_scope(ctx, "pkg", "_pkg_priv", include_local=True, is_wildcard=True).unwrap()), 1)
    assert_equal(len(lookup_in_module_scope(ctx, "pkg", "pkg_local", include_local=False, is_wildcard=True).unwrap()), 1)
    assert_equal(len(lookup_in_module_scope(ctx, "pkg", "no_such").unwrap()), 0)
    assert_true(lookup_in_module_scope(ctx, "missing_mod", "X").is_indeterminate())
    assert_true(len(ctx.state._fast_scope_ids) >= 1)

    # `lookup_module_wildcard_exports` returns non-`_` public bindings[0] and reexports[0].
    var wc = lookup_module_wildcard_exports(ctx, "pkg").unwrap()
    var saw_widget = False
    var saw_pub_fn = False
    var saw_pkg_local = False
    var saw_priv = False
    for i in range(len(wc)):
        var nm = ctx.sym_name(wc[i].name)
        if nm == "Widget":
            saw_widget = True
        elif nm == "pub_fn":
            saw_pub_fn = True
        elif nm == "pkg_local":
            saw_pkg_local = True
        elif nm == "_pkg_priv" or nm == "_priv_fn":
            saw_priv = True
    assert_true(saw_widget)
    assert_true(saw_pub_fn)
    assert_true(saw_pkg_local)
    assert_false(saw_priv)
    assert_true(lookup_module_wildcard_exports(ctx, "missing_mod").is_indeterminate())

    # `debug_reverify=True` parity for all new APIs + fast cache bypass.
    ctx.db.debug_reverify = True
    var sc_w_rv = lookup_in_module_scope(ctx, "pkg", "Widget").unwrap()
    assert_equal(len(sc_w_rv), 1)
    assert_equal(sc_w_rv[0].decl_id, exp_w1[0].decl_id)
    var wc_rv = lookup_module_wildcard_exports(ctx, "pkg").unwrap()
    assert_equal(len(wc_rv), len(wc))
    ctx.db.debug_reverify = False


def test_wildcard_reexported_extensions() raises:
    var mem = InMemoryFileSystem(working_dir="/proj")
    mem.write_file(
        "/proj/wc_fwd/__init__.mojo",
        "from .str_ext import *\nfrom .widget_ext import *\n",
    )
    mem.write_file(
        "/proj/wc_fwd/str_ext.mojo",
        "__extension String:\n    def m_fwd(self) -> Int:\n        return 1\n",
    )
    mem.write_file(
        "/proj/wc_fwd/widget_ext.mojo",
        "struct Widget:\n    pass\n__extension Widget:\n    def w_fwd(self) -> Int:\n        return 2\n",
    )
    mem.write_file(
        "/proj/wc_rev/__init__.mojo",
        "from .gizmo_ext import *\nfrom .str_ext import *\n",
    )
    mem.write_file(
        "/proj/wc_rev/str_ext.mojo",
        "__extension String:\n    def m_rev(self) -> Int:\n        return 3\n",
    )
    mem.write_file(
        "/proj/wc_rev/gizmo_ext.mojo",
        "struct Gizmo:\n    pass\n__extension Gizmo:\n    def g_rev(self) -> Int:\n        return 4\n",
    )
    mem.write_file(
        "/proj/wc_cyc/__init__.mojo",
        "from .a import *\nstruct Hub:\n    pass\n",
    )
    mem.write_file(
        "/proj/wc_cyc/a.mojo",
        "from .b import *\n__extension String:\n    def cyc_a(self) -> Int:\n        return 5\n",
    )
    mem.write_file(
        "/proj/wc_cyc/b.mojo",
        "from .a import *\n__extension String:\n    def cyc_b(self) -> Int:\n        return 6\n",
    )
    mem.write_file(
        "/proj/main.mojo",
        "from wc_fwd import Widget\nfrom wc_rev import Gizmo\nfrom wc_cyc import Hub\n",
    )
    var roots = List[String]()
    roots.append("/proj")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        include_roots=roots^,
        working_dir="/proj",
    )
    var ms = module_scope(ctx, "main").unwrap()
    # Expect exactly all 6 extensions collected:
    # wc_fwd.{str_ext,widget_ext}, wc_rev.{str_ext,gizmo_ext}, wc_cyc.{a,b}.
    assert_equal(
        len(ms.extension_decls),
        6,
        String(t"expected exactly 6 transitive wildcard extensions, got {len(ms.extension_decls)}"),
    )
    var seen_mods = List[String]()
    for ei in range(len(ms.extension_decls)):
        var edid = ms.extension_decls[ei]
        if case .some(ref eb) = ctx.state._decl_bindings.find(edid):
            seen_mods.append(eb.module_name)
    var expected_mods = List[String]()
    expected_mods.append("wc_fwd.str_ext")
    expected_mods.append("wc_fwd.widget_ext")
    expected_mods.append("wc_rev.str_ext")
    expected_mods.append("wc_rev.gizmo_ext")
    expected_mods.append("wc_cyc.a")
    expected_mods.append("wc_cyc.b")
    for mi in range(len(expected_mods)):
        var found_m = False
        for si in range(len(seen_mods)):
            if seen_mods[si] == expected_mods[mi]:
                found_m = True
                break
        assert_true(
            found_m,
            String(t"missing expected extension module {expected_mods[mi]}"),
        )
    # Resolving a prelude/missing export through mutual wildcard cycle must not emit E_QUERY_CYCLE.
    var diag_before = len(ctx.db.diagnostics.records)
    var cyc_res = resolve_export_in_module(ctx, "wc_cyc.a", "String")
    assert_false(
        cyc_res.is_indeterminate() and cyc_res.reason == IndeterminateReason.CYCLE,
        "mutual wildcard cycle must not return IndeterminateReason.CYCLE",
    )
    for di in range(diag_before, len(ctx.db.diagnostics.records)):
        assert_true(
            ctx.db.diagnostics.records[di].code != "E_QUERY_CYCLE",
            String(t"unexpected E_QUERY_CYCLE: {ctx.db.diagnostics.records[di].message}"),
        )
    # Wildcard cycle lookup must also find an export defined in the sibling module.
    var mem2 = InMemoryFileSystem(working_dir="/proj")
    mem2.write_file("/proj/wc_cyc/__init__.mojo", "from .a import *\n")
    mem2.write_file(
        "/proj/wc_cyc/a.mojo",
        "from .b import *\nfrom .c import *\n",
    )
    mem2.write_file("/proj/wc_cyc/b.mojo", "from .a import *\n")
    mem2.write_file("/proj/wc_cyc/c.mojo", "struct FoundViaWc:\n    pass\n")
    var roots2 = List[String]()
    roots2.append("/proj")
    var ctx2 = ResolverContext(
        VfsStore.in_memory(mem2^),
        include_roots=roots2^,
        working_dir="/proj",
    )
    var found_res = resolve_export_in_module(ctx2, "wc_cyc.a", "FoundViaWc")
    assert_true(found_res.is_known() and len(found_res.unwrap()) == 1)
    for di in range(len(ctx2.db.diagnostics.records)):
        assert_true(
            ctx2.db.diagnostics.records[di].code != "E_QUERY_CYCLE",
            "wildcard sibling lookup must not emit E_QUERY_CYCLE",
        )
    # Explicit `from ... import X` cycle must still report E_QUERY_CYCLE.
    var mem3 = InMemoryFileSystem(working_dir="/proj")
    mem3.write_file("/proj/exp_cyc/__init__.mojo", "")
    mem3.write_file("/proj/exp_cyc/x.mojo", "from .y import Ping\n")
    mem3.write_file("/proj/exp_cyc/y.mojo", "from .x import Ping\n")
    var roots3 = List[String]()
    roots3.append("/proj")
    var ctx3 = ResolverContext(
        VfsStore.in_memory(mem3^),
        include_roots=roots3^,
        working_dir="/proj",
    )
    var exp_res = resolve_export_in_module(ctx3, "exp_cyc.x", "Ping")
    assert_true(
        exp_res.is_indeterminate() and exp_res.reason == IndeterminateReason.CYCLE,
        "explicit import cycle must still report CYCLE",
    )
    var saw_exp_cycle = False
    for di in range(len(ctx3.db.diagnostics.records)):
        if ctx3.db.diagnostics.records[di].code == "E_QUERY_CYCLE":
            saw_exp_cycle = True
    assert_true(saw_exp_cycle, "expected E_QUERY_CYCLE for explicit import cycle")


def test_backtick_escaped_dotted_modules() raises:
    var mem = InMemoryFileSystem(working_dir="/proj")
    mem.write_file(
        "/proj/dotted.pkg/__init__.mojo",
        "def pkg_init_fn() -> Int:\n    return 1\n",
    )
    mem.write_file(
        "/proj/dotted.pkg/module.mojo",
        "def in_module() -> Int:\n    return 2\n\ndef `fn.with.dots`() -> Int:\n    return 7\n",
    )
    mem.write_file(
        "/proj/dotted.pkg/module.with.dots.mojo",
        "def in_dotted_module() -> Int:\n    return 3\n",
    )
    mem.write_file(
        "/proj/dotted.pkg/sub.pkg/__init__.mojo",
        "",
    )
    mem.write_file(
        "/proj/dotted.pkg/sub.pkg/deep.mojo",
        "def in_deep() -> Int:\n    return 4\n",
    )
    mem.write_file(
        "/proj/main.mojo",
        (
            "import `dotted.pkg`\n"
            "import `dotted.pkg`.module\n"
            "import `dotted.pkg`.`module.with.dots`\n"
            "from `dotted.pkg` import `module.with.dots`\n"
            "from `dotted.pkg`.module import `fn.with.dots`\n"
        ),
    )
    var roots = List[String]()
    roots.append("/proj")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        include_roots=roots^,
        working_dir="/proj",
    )
    var spec_pkg = resolve_module_spec(
        ctx.state.vfs, "`dotted.pkg`", ctx.state.include_roots, "/proj"
    )
    assert_true(Bool(spec_pkg), "resolve `dotted.pkg`")
    assert_equal(spec_pkg.value().kind, ModuleKind.SOURCE_PACKAGE)

    var spec_mod = resolve_module_spec(
        ctx.state.vfs, "`dotted.pkg`.`module.with.dots`", ctx.state.include_roots, "/proj"
    )
    assert_true(Bool(spec_mod), "resolve `dotted.pkg`.`module.with.dots`")
    assert_equal(spec_mod.value().kind, ModuleKind.SOURCE_MODULE)

    var spec_deep = resolve_module_spec(
        ctx.state.vfs, "`dotted.pkg`.`sub.pkg`.deep", ctx.state.include_roots, "/proj"
    )
    assert_true(Bool(spec_deep), "resolve `dotted.pkg`.`sub.pkg`.deep")
    assert_equal(spec_deep.value().kind, ModuleKind.SOURCE_MODULE)

    # Diagnostic paths render unquoted dotted component names.
    assert_equal(
        ctx.state.first_missing_module_segment("`no.such.pkg`"),
        "no.such.pkg",
    )
    assert_equal(
        diagnose_module_lookup(
            ctx.state.vfs,
            "`dotted.pkg`.`module.with.dots`.nested",
            ctx.state.include_roots,
            "/proj",
        ),
        "'module.with.dots' is a module, not a package; it has no nested module or package 'nested'",
    )

    # Imports and backtick-escaped def identifiers resolve under stripped names.
    assert_equal(
        len(lookup_in_module_scope(ctx, "main", "dotted.pkg", include_local=True).unwrap()),
        1,
    )
    assert_equal(
        len(lookup_in_module_scope(ctx, "main", "module.with.dots", include_local=True).unwrap()),
        1,
    )
    assert_equal(
        len(lookup_in_module_scope(ctx, "main", "fn.with.dots", include_local=True).unwrap()),
        1,
    )
    assert_equal(len(ctx.db.diagnostics.records), 0)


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
        "test_std_package_reexports_and_internal_visibility",
        test_std_package_reexports_and_internal_visibility,
    )
    runner.run(
        "test_all_std_reexports_resolve_in_base_image",
        test_all_std_reexports_resolve_in_base_image,
    )
    runner.run(
        "test_import_cycle_detection_and_cancellation",
        test_import_cycle_detection_and_cancellation,
    )
    runner.run(
        "test_vfs_change_epoch_and_fast_cache_invalidation",
        test_vfs_change_epoch_and_fast_cache_invalidation,
    )
    runner.run(
        "test_zero_copy_lookup_apis",
        test_zero_copy_lookup_apis,
    )
    runner.run(
        "test_wildcard_reexported_extensions",
        test_wildcard_reexported_extensions,
    )
    runner.run(
        "test_backtick_escaped_dotted_modules",
        test_backtick_escaped_dotted_modules,
    )
    runner.finish()
