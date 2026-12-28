"""Unit tests for `mo_v4.vfs`: FileSystem, FileText, Durability, VfsStore, and MT safety."""

from std.atomic import Atomic, Ordering
from std.collections import List, Optional
from std.ffi import c_int, external_call
from std.memory import MutOpaquePointer, Pointer
from std.os import mkdir, remove, rmdir
from std.os.path import join
from std.sys import inlined_assembly

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_not_equal,
    assert_raises,
    assert_true,
)
from mo_v4.base.hash import hash128
from mo_v4.base.ids import FileId
from mo_v4.base.sync import FrozenArc
from mo_v4.vfs import (
    AnyFileSystem,
    Durability,
    FileSystem,
    FileText,
    InMemoryFileSystem,
    OsFileSystem,
    VfsStore,
)
from perno import ComputePool
from perno.spi import compute_pool_config


@inline(.always)
def _keep_alive[T: AnyType](p: MutPointer[T, MutUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](MutOpaquePointer[MutUnsafeUntrackedOrigin](unsafe_from_address=Int(p)))


def _getpid() -> Int:
    return Int(external_call["getpid", c_int]())


def _write_os_file(path: String, text: String) raises:
    with open(path, "w") as fh:
        fh.write(text)


def _make_temp_dir(tag: String) raises -> String:
    var dir_path = String(t"/tmp/mo_v4_test_vfs_{_getpid()}_{tag}")
    try:
        rmdir(dir_path)
    except:
        pass
    mkdir(dir_path)
    return dir_path^


def _cleanup_temp_dir(
    dir_path: String, files: List[String], subdirs: List[String]
):
    for i in range(len(files)):
        try:
            remove(files[i])
        except:
            pass
    for i in range(len(subdirs)):
        try:
            rmdir(subdirs[i])
        except:
            pass
    try:
        rmdir(dir_path)
    except:
        pass


def test_durability_constants_and_ordering() raises:
    assert_equal(Durability.LOW.raw, UInt8(0))
    assert_equal(Durability.MEDIUM.raw, UInt8(1))
    assert_equal(Durability.HIGH.raw, UInt8(2))
    assert_true(Durability.LOW < Durability.MEDIUM)
    assert_true(Durability.MEDIUM < Durability.HIGH)
    assert_true(Durability.HIGH > Durability.LOW)
    assert_true(Durability.MEDIUM <= Durability.MEDIUM)
    assert_true(Durability.MEDIUM >= Durability.MEDIUM)
    assert_not_equal(Durability.LOW, Durability.HIGH)
    assert_equal(String(Durability.LOW), "LOW")
    assert_equal(String(Durability.MEDIUM), "MEDIUM")
    assert_equal(String(Durability.HIGH), "HIGH")


def test_file_text_hash_and_bytes() raises:
    var sample = String("def hello(): # café 🚀\n    return 42\n")
    var expected_h = hash128(sample.as_bytes())
    var ft = FileText(sample.copy())
    assert_equal(ft.byte_length(), UInt64(len(sample.as_bytes())))
    assert_true(ft.byte_length() > UInt64(0))
    assert_equal(ft.hash_lo(), expected_h[0])
    assert_equal(ft.hash_hi(), expected_h[1])
    assert_equal(ft.content_hash()[0], expected_h[0])
    assert_equal(ft.content_hash()[1], expected_h[1])
    assert_equal(ft.text(), sample)

    var ft_same = FileText(sample.copy())
    var ft_diff = FileText(String("def hello():\n    return 43\n"))
    assert_true(ft.same_content(ft_same))
    assert_true(ft == ft_same)
    assert_false(ft.same_content(ft_diff))
    assert_false(ft == ft_diff)


def test_os_filesystem_posix_reads() raises:
    var tmp = _make_temp_dir("osfs")
    var sub = join(tmp, "sub")
    mkdir(sub)
    var f_empty = join(tmp, "empty.mojo")
    var f_utf8 = join(tmp, "utf8.mojo")
    var f_large = join(tmp, "large.mojo")
    var f_nested = join(sub, "nested.mojo")

    var files = List[String]()
    files.append(f_empty.copy())
    files.append(f_utf8.copy())
    files.append(f_large.copy())
    files.append(f_nested.copy())
    var subdirs = List[String]()
    subdirs.append(sub.copy())

    try:
        var utf8_text = String("alias Ω = 1 # naïve 日本語 🔥\n")
        var large_line = String("var line_payload = 0123456789abcdef\n")
        var large_text = String("")
        # > 140 KiB to exercise multi-chunk read behavior.
        for _ in range(4000):
            large_text += large_line

        _write_os_file(f_empty, String(""))
        _write_os_file(f_utf8, utf8_text)
        _write_os_file(f_large, large_text)
        _write_os_file(f_nested, String("fn nested(): pass\n"))

        var fs = OsFileSystem()
        assert_true(fs.exists(tmp))
        assert_true(fs.is_dir(tmp))
        assert_true(fs.exists(f_utf8))
        assert_false(fs.is_dir(f_utf8))
        assert_false(fs.exists(join(tmp, "missing.mojo")))
        assert_false(fs.is_dir(join(tmp, "missing.mojo")))

        assert_equal(fs.read_file(f_empty), String(""))
        assert_equal(fs.read_file(f_utf8), utf8_text)
        assert_equal(fs.read_file(f_large), large_text)
        assert_equal(fs.read_file(f_nested), String("fn nested(): pass\n"))

        var ents = fs.list_dir(tmp)
        assert_equal(len(ents), 4)
        assert_equal(ents[0], "empty.mojo")
        assert_equal(ents[1], "large.mojo")
        assert_equal(ents[2], "sub")
        assert_equal(ents[3], "utf8.mojo")

        with assert_raises():
            _ = fs.read_file(join(tmp, "missing.mojo"))
        with assert_raises():
            _ = fs.read_file(tmp)
    finally:
        _cleanup_temp_dir(tmp, files, subdirs)


def test_in_memory_filesystem() raises:
    var mem = InMemoryFileSystem(working_dir="/workspace")
    mem.write_file("src/a.mojo", "fn a(): pass\n")
    mem.write_file("/workspace/src/b.mojo", "fn b(): pass\n")
    mem.write_file("/workspace/src/pkg/c.mojo", "fn c(): pass\n")
    mem.mkdir("/workspace/empty_dir")
    mem.add_symlink("/workspace/link_a.mojo", "/workspace/src/a.mojo")

    assert_true(mem.exists("/workspace"))
    assert_true(mem.is_dir("/workspace"))
    assert_true(mem.exists("src/a.mojo"))
    assert_false(mem.is_dir("src/a.mojo"))
    assert_true(mem.exists("/workspace/src/pkg"))
    assert_true(mem.is_dir("/workspace/src/pkg"))
    assert_true(mem.exists("/workspace/empty_dir"))
    assert_true(mem.is_dir("/workspace/empty_dir"))
    assert_false(mem.exists("/workspace/missing.mojo"))

    assert_equal(mem.read_file("src/a.mojo"), "fn a(): pass\n")
    assert_equal(
        mem.read_file("/workspace/src/../src/b.mojo"), "fn b(): pass\n"
    )
    assert_equal(mem.read_file("/workspace/link_a.mojo"), "fn a(): pass\n")

    var top = mem.list_dir("/workspace")
    assert_equal(len(top), 3)
    assert_equal(top[0], "empty_dir")
    assert_equal(top[1], "link_a.mojo")
    assert_equal(top[2], "src")

    var src_ents = mem.list_dir("src")
    assert_equal(len(src_ents), 3)
    assert_equal(src_ents[0], "a.mojo")
    assert_equal(src_ents[1], "b.mojo")
    assert_equal(src_ents[2], "pkg")

    mem.remove_file("src/b.mojo")
    assert_false(mem.exists("src/b.mojo"))
    with assert_raises():
        _ = mem.read_file("src/b.mojo")
    with assert_raises():
        _ = mem.list_dir("src/a.mojo")

    # Trait dispatch check via helper.
    def _read_via_trait[F: FileSystem](fs: F, p: String) raises -> String:
        return fs.read_file(p)

    assert_equal(_read_via_trait(mem, "src/a.mojo"), "fn a(): pass\n")
    var any_fs = AnyFileSystem.memory(mem^)
    assert_equal(_read_via_trait(any_fs, "src/a.mojo"), "fn a(): pass\n")


def test_in_memory_fallback_shadows_os() raises:
    var tmp = _make_temp_dir("fallback")
    var f_disk = join(tmp, "disk.mojo")
    var f_hidden = join(tmp, "hidden.mojo")
    var files = List[String]()
    files.append(f_disk.copy())
    files.append(f_hidden.copy())

    try:
        _write_os_file(f_disk, "disk v1\n")
        _write_os_file(f_hidden, "should be hidden\n")

        var mem = InMemoryFileSystem(working_dir=tmp, fallback_to_os=True)
        assert_equal(mem.read_file("disk.mojo"), "disk v1\n")
        mem.write_file("disk.mojo", "virtual v2\n")
        mem.write_file("only_mem.mojo", "mem only\n")
        mem.remove_file("hidden.mojo")

        assert_equal(mem.read_file("disk.mojo"), "virtual v2\n")
        assert_equal(mem.read_file("only_mem.mojo"), "mem only\n")
        assert_false(mem.exists("hidden.mojo"))
        var ents = mem.list_dir(tmp)
        assert_equal(len(ents), 2)
        assert_equal(ents[0], "disk.mojo")
        assert_equal(ents[1], "only_mem.mojo")
    finally:
        _cleanup_temp_dir(tmp, files, List[String]())


def test_vfs_overlay_shadowing_and_close_restores_disk() raises:
    var mem = InMemoryFileSystem(working_dir="/proj")
    mem.write_file("/proj/main.mojo", "fn main(): pass\n")
    var vfs = VfsStore.in_memory(mem^)

    var fid = vfs.file_id_for_path("/proj/./sub/../main.mojo")
    assert_true(fid.is_valid())
    assert_equal(vfs.durability(fid), Durability.MEDIUM)
    assert_equal(vfs.version(fid), UInt64(0))
    assert_false(vfs.has_overlay(fid))

    var t0_opt = vfs.read(fid)
    assert_true(t0_opt)
    var t0 = t0_opt.value()
    assert_equal(t0.get().text(), "fn main(): pass\n")
    assert_equal(vfs.version(fid), UInt64(1))

    # Cache hit returns the exact same FrozenArc allocation.
    var t0_dup = vfs.read(fid).value()
    assert_true(t0 is t0_dup)

    # Opening overlay with identical text switches durability -> LOW without version bump.
    var fid_ov = vfs.open_overlay("/proj/main.mojo", "fn main(): pass\n")
    assert_equal(fid_ov, fid)
    assert_true(vfs.has_overlay(fid))
    assert_equal(vfs.durability(fid), Durability.LOW)
    assert_equal(vfs.version(fid), UInt64(1))

    # Updating overlay shadows disk and bumps version.
    var changed = vfs.update_overlay("/proj/main.mojo", "fn main(): print(1)\n")
    assert_true(changed)
    assert_equal(vfs.version(fid), UInt64(2))
    var t_ov = vfs.read(fid).value()
    assert_equal(t_ov.get().text(), "fn main(): print(1)\n")
    # Previously acquired snapshot stays immutable.
    assert_equal(t0.get().text(), "fn main(): pass\n")

    # Closing overlay restores disk read at MEDIUM and bumps version because disk != overlay.
    vfs.close_overlay("/proj/main.mojo")
    assert_false(vfs.has_overlay(fid))
    assert_equal(vfs.durability(fid), Durability.MEDIUM)
    assert_equal(vfs.version(fid), UInt64(3))
    assert_equal(vfs.read(fid).value().get().text(), "fn main(): pass\n")

    # Virtual-only overlay absent on disk disappears on close.
    var fid_virt = vfs.open_overlay("/proj/scratch.mojo", "var x = 1\n")
    assert_true(vfs.exists("/proj/scratch.mojo"))
    assert_true(vfs.is_dir("/proj"))
    assert_false(vfs.is_dir("/proj/scratch.mojo"))
    var dir_ents = vfs.list_dir("/proj")
    assert_equal(len(dir_ents), 2)
    assert_equal(dir_ents[0], "main.mojo")
    assert_equal(dir_ents[1], "scratch.mojo")
    assert_equal(vfs.version(fid_virt), UInt64(1))
    assert_equal(vfs.durability(fid_virt), Durability.LOW)

    vfs.close_overlay(fid_virt)
    assert_false(vfs.has_overlay(fid_virt))
    assert_equal(vfs.durability(fid_virt), Durability.MEDIUM)
    assert_false(vfs.read(fid_virt))
    assert_equal(vfs.version(fid_virt), UInt64(2))
    assert_false(vfs.exists("/proj/scratch.mojo"))


def test_vfs_identical_text_dedup_and_disk_save() raises:
    var tmp = _make_temp_dir("dedup")
    var f_saved = join(tmp, "saved.mojo")
    var files = List[String]()
    files.append(f_saved.copy())

    try:
        _write_os_file(f_saved, "fn v1(): pass\n")
        var vfs = VfsStore(OsFileSystem())

        var fid = vfs.file_id_for_path(f_saved)
        assert_equal(vfs.read(fid).value().get().text(), "fn v1(): pass\n")
        assert_equal(vfs.version(fid), UInt64(1))

        # Identical open_overlay & update_overlay (path and FileId) do not bump version.
        var fid2 = vfs.open_overlay(f_saved, "fn v1(): pass\n")
        assert_equal(fid2, fid)
        var arc1 = vfs.read(fid).value()
        assert_equal(vfs.version(fid), UInt64(1))

        assert_false(vfs.update_overlay(f_saved, "fn v1(): pass\n"))
        assert_equal(vfs.version(fid), UInt64(1))
        var arc2 = vfs.read(fid).value()
        assert_true(arc1 is arc2)

        assert_false(vfs.update_overlay(fid, "fn v1(): pass\n"))
        assert_equal(vfs.version(fid), UInt64(1))

        # Different content bumps version.
        assert_true(vfs.update_overlay(fid, "fn v2(): pass\n"))
        assert_equal(vfs.version(fid), UInt64(2))
        assert_false(vfs.update_overlay(fid, "fn v2(): pass\n"))
        assert_equal(vfs.version(fid), UInt64(2))

        # Simulate editor saving v2 to disk before close -> NO version bump!
        _write_os_file(f_saved, "fn v2(): pass\n")
        vfs.close_overlay(f_saved)
        assert_equal(vfs.durability(fid), Durability.MEDIUM)
        assert_equal(vfs.version(fid), UInt64(2))
        assert_equal(vfs.read(fid).value().get().text(), "fn v2(): pass\n")

        # Disk reload with identical content does NOT bump version.
        assert_false(vfs.reload_from_disk(fid))
        assert_equal(vfs.version(fid), UInt64(2))
        vfs.invalidate(fid)
        assert_equal(vfs.read(fid).value().get().text(), "fn v2(): pass\n")
        assert_equal(vfs.version(fid), UInt64(2))

        # External disk edit bumps version on reload.
        _write_os_file(f_saved, "fn v3(): pass\n")
        assert_true(vfs.reload_from_disk(fid))
        assert_equal(vfs.version(fid), UInt64(3))
        assert_equal(vfs.read(fid).value().get().text(), "fn v3(): pass\n")
    finally:
        _cleanup_temp_dir(tmp, files, List[String]())


def test_vfs_durability_transitions_and_file_id_stability() raises:
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/stdlib/core.mojo", "struct Core: pass\n")
    mem.write_file("/ws/app.mojo", "fn app(): pass\n")
    var vfs = VfsStore.in_memory(mem^)

    # Base/stdlib file marked HIGH.
    var fid_base = vfs.set_durability("/ws/stdlib/core.mojo", Durability.HIGH)
    assert_equal(fid_base.raw, UInt32(0))
    assert_equal(vfs.durability(fid_base), Durability.HIGH)
    assert_equal(vfs.read(fid_base).value().get().text(), "struct Core: pass\n")
    # Reading preserves HIGH durability.
    assert_equal(vfs.durability(fid_base), Durability.HIGH)

    # Opening overlay transitions to LOW; closing restores MEDIUM.
    _ = vfs.open_overlay("/ws/stdlib/core.mojo", "struct Core: var x: Int\n")
    assert_equal(vfs.durability(fid_base), Durability.LOW)
    vfs.close_overlay("/ws/stdlib/core.mojo")
    assert_equal(vfs.durability(fid_base), Durability.MEDIUM)
    vfs.set_durability(fid_base, Durability.HIGH)
    assert_equal(vfs.durability(fid_base), Durability.HIGH)

    # Monotonic never-reused FileIds.
    var fid_app = vfs.file_id_for_path("/ws/app.mojo")
    var fid_tmp = vfs.open_overlay("/ws/temp.mojo", "temp\n")
    assert_equal(fid_app.raw, UInt32(1))
    assert_equal(fid_tmp.raw, UInt32(2))
    vfs.close_overlay(fid_tmp)
    var fid_next = vfs.file_id_for_path("/ws/next.mojo")
    assert_equal(fid_next.raw, UInt32(3))
    assert_equal(vfs.file_id_for_path("/ws/temp.mojo"), fid_tmp)
    assert_equal(vfs.path_for_file_id(fid_app).value(), "/ws/app.mojo")
    assert_equal(vfs.file_count(), 4)
    assert_false(vfs.lookup_file_id("/ws/unseen.mojo"))
    assert_equal(vfs.file_count(), 4)

    # Invalid FileId safety.
    assert_false(vfs.read(FileId.INVALID))
    assert_equal(vfs.version(FileId.INVALID), UInt64(0))
    assert_equal(vfs.durability(FileId.INVALID), Durability.MEDIUM)
    assert_false(vfs.path_for_file_id(FileId.INVALID))
    assert_false(vfs.update_overlay(FileId.INVALID, "nope"))
    assert_false(vfs.has_overlay(FileId.INVALID))


def test_vfs_concurrent_mt_reads_writes() raises:
    comptime N_FILES = 16
    comptime N_WORKERS = 64
    comptime ITERS = 64

    var mem = InMemoryFileSystem(working_dir="/mt")
    var paths = List[String](capacity=N_FILES)
    for i in range(N_FILES):
        var p = String(t"/mt/mod_{i}.mojo")
        mem.write_file(p, String(t"fn disk_{i}(): pass\n"))
        paths.append(p^)

    var vfs = VfsStore.in_memory(mem^)
    var fids = List[FileId](capacity=N_FILES)
    for i in range(N_FILES):
        var fid = vfs.file_id_for_path(paths[i])
        fids.append(fid)
        assert_equal(
            vfs.read(fid).value().get().text(), String(t"fn disk_{i}(): pass\n")
        )

    # Pre-build valid payloads so we verify zero torn/corrupt snapshots.
    var payload_a = List[String](capacity=N_FILES)
    var payload_b = List[String](capacity=N_FILES)
    var payload_d = List[String](capacity=N_FILES)
    for i in range(N_FILES):
        payload_d.append(String(t"fn disk_{i}(): pass\n"))
        payload_a.append(String(t"fn overlay_a_{i}(): return 1\n"))
        payload_b.append(String(t"fn overlay_b_{i}(): return 2\n"))

    var errors = Atomic[Int](0)
    var reads_ok = Atomic[Int](0)
    var writes_ok = Atomic[Int](0)

    var vfs_p = Pointer(to=vfs).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var paths_p = Pointer(to=paths).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var fids_p = Pointer(to=fids).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var pd_p = Pointer(to=payload_d).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var pa_p = Pointer(to=payload_a).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var pb_p = Pointer(to=payload_b).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var err_p = Pointer(to=errors).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var rok_p = Pointer(to=reads_ok).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var wok_p = Pointer(to=writes_ok).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    with ComputePool(compute_pool_config(num_threads=4)) as pool:

        def _worker(
            lo: Int, hi: Int
        ) {
            imm vfs_p,
            imm paths_p,
            imm fids_p,
            imm pd_p,
            imm pa_p,
            imm pb_p,
            imm err_p,
            imm rok_p,
            imm wok_p,
        }:
            for w in range(lo, hi):
                for step in range(ITERS):
                    var idx = (w + step) & (N_FILES - 1)
                    var fid = fids_p[][idx]
                    ref path = paths_p[][idx]
                    var mode = (w * 3 + step) & 7
                    if mode == 0:
                        var got_id = vfs_p[].open_overlay(path, pa_p[][idx])
                        if got_id != fid:
                            _ = err_p[].fetch_add[ordering=.relaxed](1)
                        _ = wok_p[].fetch_add[ordering=.relaxed](1)
                    elif mode == 1:
                        _ = vfs_p[].update_overlay(fid, pb_p[][idx])
                        _ = wok_p[].fetch_add[ordering=.relaxed](1)
                    elif mode == 2:
                        # Repeated identical write check under contention.
                        _ = vfs_p[].update_overlay(path, pb_p[][idx])
                        _ = wok_p[].fetch_add[ordering=.relaxed](1)
                    elif mode == 3:
                        vfs_p[].close_overlay(fid)
                        _ = wok_p[].fetch_add[ordering=.relaxed](1)
                    elif mode == 4:
                        vfs_p[].set_durability(
                            fid,
                            Durability.HIGH if (step & 1)
                            == 0 else Durability.MEDIUM,
                        )
                        _ = wok_p[].fetch_add[ordering=.relaxed](1)
                    else:
                        var opt = vfs_p[].read(fid)
                        if not opt:
                            _ = err_p[].fetch_add[ordering=.relaxed](100)
                            continue
                        var snap = opt.value()
                        ref txt = snap.get().text()
                        var h = hash128(txt.as_bytes())
                        var hash_ok = (
                            h[0] == snap.get().hash_lo()
                            and h[1] == snap.get().hash_hi()
                            and UInt64(len(txt.as_bytes()))
                            == snap.get().byte_length()
                        )
                        var val_ok = (
                            txt == pd_p[][idx]
                            or txt == pa_p[][idx]
                            or txt == pb_p[][idx]
                        )
                        if not hash_ok:
                            _ = err_p[].fetch_add[ordering=.relaxed](10_000)
                        elif not val_ok:
                            _ = err_p[].fetch_add[ordering=.relaxed](1_000_000)
                        else:
                            _ = rok_p[].fetch_add[ordering=.relaxed](1)

        pool[].parallel_for_chunks(0, N_WORKERS, 8, _worker)

    # Tracked post-join references + compiler barriers preventing ASAP drop.
    _keep_alive(vfs_p)
    _keep_alive(paths_p)
    _keep_alive(fids_p)
    _keep_alive(pd_p)
    _keep_alive(pa_p)
    _keep_alive(pb_p)
    _keep_alive(err_p)
    _keep_alive(rok_p)
    _keep_alive(wok_p)

    assert_equal(len(paths), N_FILES)
    assert_equal(len(fids), N_FILES)
    assert_equal(len(payload_d), N_FILES)
    assert_equal(len(payload_a), N_FILES)
    assert_equal(len(payload_b), N_FILES)
    assert_equal(errors.load[ordering=.acquire](), 0)
    assert_true(reads_ok.load[ordering=.acquire]() > 0)
    assert_true(writes_ok.load[ordering=.acquire]() > 0)
    assert_equal(vfs.file_count(), N_FILES)

    # Every file stabilizes back to its disk text after closing overlays.
    for i in range(N_FILES):
        vfs.close_overlay(paths[i])
        assert_equal(vfs.durability(fids[i]), Durability.MEDIUM)
        assert_equal(vfs.read(fids[i]).value().get().text(), payload_d[i])
        assert_true(vfs.version(fids[i]) >= UInt64(1))


def _symlink(target: String, link_path: String) raises:
    var t = target
    var l = link_path
    var rc = external_call["symlink", c_int](
        t.as_c_string_span(), l.as_c_string_span()
    )
    _ = t.byte_length()
    _ = l.byte_length()
    assert_equal(Int(rc), 0)


def test_vfs_stat_kind_and_normalize_path_cache() raises:
    var tmp = _make_temp_dir("statnorm")
    var real_dir = join(tmp, "real_dir")
    mkdir(real_dir)
    var link_dir = join(tmp, "link_dir")
    var f_real = join(real_dir, "real.mojo")
    var f_link = join(real_dir, "alias.mojo")
    var f_swap = join(real_dir, "swap.mojo")
    var f_missing = join(real_dir, "missing.mojo")

    var files = List[String]()
    files.append(f_swap.copy())
    files.append(f_link.copy())
    files.append(f_real.copy())
    files.append(link_dir.copy())
    var subdirs = List[String]()
    subdirs.append(real_dir.copy())

    try:
        _write_os_file(f_real, "def real_fn(): pass\n")
        _write_os_file(f_swap, "def swap_v1(): pass\n")
        _symlink(f_real, f_link)
        _symlink(real_dir, link_dir)

        var vfs = VfsStore(OsFileSystem())
        # `stat_kind` across absent / file / dir / symlink / overlay.
        assert_equal(vfs.stat_kind(String("")), UInt8(0))
        assert_equal(vfs.stat_kind(f_missing), UInt8(0))
        assert_equal(vfs.stat_kind(f_real), UInt8(1))
        assert_equal(vfs.stat_kind(real_dir), UInt8(2))
        assert_equal(vfs.stat_kind(f_link), UInt8(1))
        assert_equal(vfs.stat_kind(link_dir), UInt8(2))

        # Overlay creates virtual file and virtual parent dir in `overlay_indices`.
        var virt_file = join(tmp, "virt_pkg/mod.mojo")
        var virt_dir = join(tmp, "virt_pkg")
        var fid_virt = vfs.open_overlay(virt_file, "def v(): pass\n")
        assert_equal(vfs.stat_kind(virt_file), UInt8(1))
        assert_equal(vfs.stat_kind(virt_dir), UInt8(2))
        assert_true(vfs.exists(virt_file))
        assert_false(vfs.is_dir(virt_file))
        assert_true(vfs.is_dir(virt_dir))
        var vlist = vfs.list_dir(virt_dir)
        assert_equal(len(vlist), 1)
        assert_equal(vlist[0], "mod.mojo")
        vfs.close_overlay(fid_virt)
        assert_equal(vfs.stat_kind(virt_file), UInt8(0))
        assert_equal(vfs.stat_kind(virt_dir), UInt8(0))

        # `normalize_path` cache resolves symlinks and non-existent probes consistently.
        var canon_real = vfs.normalize_path(f_real)
        var canon_link = vfs.normalize_path(f_link)
        var canon_via_link_dir = vfs.normalize_path(join(link_dir, "real.mojo"))
        var canon_missing_via_link = vfs.normalize_path(
            join(link_dir, "missing.mojo")
        )
        assert_equal(canon_link, canon_real)
        assert_equal(canon_via_link_dir, canon_real)
        assert_equal(canon_missing_via_link, vfs.normalize_path(f_missing))

        # Repeated cache hit stays identical.
        var canon_real_dir = vfs.normalize_path(real_dir)
        assert_equal(
            vfs.normalize_path(f_swap), join(canon_real_dir, "swap.mojo")
        )

        # Replacing `swap.mojo` with a symlink becomes visible after `reload_from_disk`.
        var fid_swap = vfs.file_id_for_path(f_swap)
        remove(f_swap)
        _symlink(f_real, f_swap)
        # Cached pre-reload value remains until explicit reload_from_disk.
        assert_equal(
            vfs.normalize_path(f_swap), join(canon_real_dir, "swap.mojo")
        )
        _ = vfs.reload_from_disk(fid_swap)
        assert_equal(vfs.normalize_path(f_swap), canon_real)
        assert_equal(vfs.stat_kind(f_swap), UInt8(1))
    finally:
        _cleanup_temp_dir(tmp, files, subdirs)


def test_vfs_overlay_epoch_guards() raises:
    var mem = InMemoryFileSystem()
    var p_ov = String("/ws/ov.mojo")
    var p_disk_fid = String("/ws/disk_fid.mojo")
    var p_disk_path = String("/ws/disk_path.mojo")
    var txt = String("def f() -> Int:\n    return 1\n")
    mem.write_file(p_disk_fid, txt)
    mem.write_file(p_disk_path, txt)
    var vfs = VfsStore(mem^)

    # 1. Unchanged active overlay via path and FileId overloads must not bump change_epoch.
    var fid_ov = vfs.open_overlay(p_ov, txt)
    var ep0 = vfs.change_epoch()
    assert_false(vfs.update_overlay(p_ov, txt))
    assert_equal(vfs.change_epoch(), ep0)
    assert_false(vfs.update_overlay(fid_ov, txt))
    assert_equal(vfs.change_epoch(), ep0)
    assert_true(
        vfs.update_overlay(p_ov, String("def f() -> Int:\n    return 2\n"))
    )
    assert_true(vfs.change_epoch() > ep0)

    # 2. Disk-backed file manually set to Durability.LOW must still bump epochs on first overlay.
    var fid_d1 = vfs.file_id_for_path(p_disk_fid)
    assert_equal(vfs.read(fid_d1).value().get().text(), txt)
    vfs.set_durability(fid_d1, Durability.LOW)
    var ep1 = vfs.change_epoch()
    assert_false(vfs.update_overlay(fid_d1, txt))
    assert_true(vfs.change_epoch() > ep1)
    var ep1_after = vfs.change_epoch()
    assert_false(vfs.update_overlay(fid_d1, txt))
    assert_equal(vfs.change_epoch(), ep1_after)

    var fid_d2 = vfs.file_id_for_path(p_disk_path)
    assert_equal(vfs.read(fid_d2).value().get().text(), txt)
    vfs.set_durability(fid_d2, Durability.LOW)
    var ep2 = vfs.change_epoch()
    assert_false(vfs.update_overlay(p_disk_path, txt))
    assert_true(vfs.change_epoch() > ep2)
    var ep2_after = vfs.change_epoch()
    assert_false(vfs.update_overlay(p_disk_path, txt))
    assert_equal(vfs.change_epoch(), ep2_after)


def main() raises:
    var runner = TestRunner("mo_v4.vfs")
    runner.run(
        "durability_constants_and_ordering",
        test_durability_constants_and_ordering,
    )
    runner.run("file_text_hash_and_bytes", test_file_text_hash_and_bytes)
    runner.run("os_filesystem_posix_reads", test_os_filesystem_posix_reads)
    runner.run("in_memory_filesystem", test_in_memory_filesystem)
    runner.run(
        "in_memory_fallback_shadows_os", test_in_memory_fallback_shadows_os
    )
    runner.run(
        "vfs_overlay_shadowing_and_close_restores_disk",
        test_vfs_overlay_shadowing_and_close_restores_disk,
    )
    runner.run(
        "vfs_identical_text_dedup_and_disk_save",
        test_vfs_identical_text_dedup_and_disk_save,
    )
    runner.run(
        "vfs_durability_transitions_and_file_id_stability",
        test_vfs_durability_transitions_and_file_id_stability,
    )
    runner.run(
        "vfs_concurrent_mt_reads_writes", test_vfs_concurrent_mt_reads_writes
    )
    runner.run(
        "vfs_stat_kind_and_normalize_path_cache",
        test_vfs_stat_kind_and_normalize_path_cache,
    )
    runner.run("vfs_overlay_epoch_guards", test_vfs_overlay_epoch_guards)
    runner.finish()
