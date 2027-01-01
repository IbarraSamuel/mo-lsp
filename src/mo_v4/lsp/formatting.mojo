"""LSP 3.17 Formatting, Range Formatting, On-Type Formatting & Linked Editing Ranges.

- `discover_mojo_formatter`: probes configured `mojoPath` / sibling `mblack` -> `mblack` on `PATH` -> `mojo` on `PATH` -> `("", "none")` (in-process `mo_v4.fmt` backend). Intentionally does NOT probe `/proc/self/exe` sibling `.pixi` directories.
- `compute_document_formatting` & `compute_range_formatting`: native in-process `mo_v4.fmt` backend by default (reusing structured CST when available), plus bounded `poll()`-multiplexed non-blocking `posix_spawnp` runner for explicit `mblack -t mojo --quiet -` (or temp-file `mojo format`) with 5,000 ms deadline, `CancelToken` polling, 16 MiB cap, interleaved `POLLOUT`/`POLLIN` (zero >64 KiB pipe deadlock), `SIGKILL` + `waitpid` reap, parse-error safety (`rc=123` -> `[]`), and minimal line-diff `TextEdit[]`.
- `compute_on_type_formatting`: strictly in-process (`< 0.5 ms`, never spawns subprocess) for triggers `"\n"` and `":"`, using `GreenTree` token spans when supplied with `MlSpansIndex` / line-scan fallback for incomplete lines and unclosed strings.
- `compute_linked_editing_ranges`: strictly in-process (`< 0.5 ms`), CST-backed traversal via `token_at_offset` and enclosing `DECL_*` / `HEADER` / `BLOCK` nodes for locals, params, and `self.<field>` (excluding nested inner types and nested functions).
"""

from std.collections import Array, Dict, ImmSpan, List, Optional, Set
from std.ffi import c_int, c_size_t, c_ssize_t, c_uint, external_call
from std.memory import (
    ImmOpaquePointer,
    ImmPointer,
    MutOpaquePointer,
    MutPointer,
    Pointer,
)
from std.os import remove
from std.os.path import basename, dirname, isdir, isfile, join
from std.sys import CompilationTarget, stderr
from std.time import perf_counter_ns

from mo_v4.base import (
    CancelToken,
    FileLineIndex,
    FrozenArc,
    LspPosition,
    LspRange,
    StringInterner,
)
from mo_v4.lsp.protocol import (
    LspFormattingOptions,
    LspLinkedEditingRanges,
    LspTextEdit,
)
from mo_v4.lsp.syntax_features import (
    MlSpansIndex,
    build_ml_spans_index,
)
from mo_v4.mojoc_base import (
    default_cache_dir,
    ensure_dir_all,
    posix_getenv,
    posix_getpid,
)
from mo_v4.mojoc_base.mpkg import safe_normpath
from mo_v4.fmt import (
    FMT_ERR_CANCELLED,
    FMT_ERR_SYNTAX,
    FormatOptions,
    FormatResult,
    format_range,
    format_source,
    format_tree,
)
from mo_v4.syntax import (
    GreenArena,
    GreenHandle,
    GreenTree,
    ItemTree,
    PARSE_STRUCTURED,
    RedNode,
    SyntaxKind,
    lookup_keyword,
    parse_source,
    token_at_offset,
)
from perno.sys.posix import CLOCK_MONOTONIC, clock_gettime_nsec_np, errno_val
from perno.sys.socket import (
    O_RDONLY,
    POLLERR,
    POLLHUP,
    POLLIN,
    POLLOUT,
    close as sys_close,
    fcntl,
    set_nonblocking,
)


comptime FORMAT_TIMEOUT_MS: Int = 5000
comptime FORMAT_MAX_OUTPUT_BYTES: Int = 16 * 1024 * 1024
comptime FORMAT_POLL_TICK_MS: c_int = 25
comptime FORMAT_READ_CHUNK: Int = 16384
comptime FORMAT_WRITE_CHUNK: Int = 65536
comptime FORMAT_MAX_STDERR_CAPTURE: Int = 65536
comptime FORMAT_DIFF_LOOKAHEAD: Int = 64
comptime LINKED_WORD_PATTERN: StaticString = "[A-Za-z_][A-Za-z0-9_]*"

comptime _FMT_STDIN_FILENO: c_int = 0
comptime _FMT_STDOUT_FILENO: c_int = 1
comptime _FMT_STDERR_FILENO: c_int = 2
comptime _FMT_F_SETFD: c_int = 2
comptime _FMT_FD_CLOEXEC: c_int = 1
comptime _FMT_WNOHANG: c_int = 1
comptime _FMT_SIGKILL: c_int = 9
comptime _FMT_SIGPIPE: c_int = 13
comptime _FMT_EINTR: Int32 = 4
comptime _FMT_EPIPE: Int32 = 32
comptime _FMT_EAGAIN: Int32 = Int32(
    35
) if CompilationTarget.is_macos() else Int32(11)


@fieldwise_init
struct _FmtPollFd(Defaultable, TrivialRegisterPassable):
    var fd: c_int
    var events: Int16
    var revents: Int16

    def __init__(out self):
        self.fd = -1
        self.events = 0
        self.revents = 0


def _log_fmt_warn(op: StaticString, detail: String):
    print(
        "[mo-lsp] level=warn method=formatting.",
        op,
        " id=- detail=",
        detail,
        sep="",
        file=stderr,
        flush=True,
    )


def _fmt_keep_alive_imm(p: ImmOpaquePointer[ImmUnsafeUntrackedOrigin]):
    _ = p


def _fmt_contains_nul(s: String) -> Bool:
    var bs = s.as_bytes()
    for i in range(len(bs)):
        if bs[i] == UInt8(0):
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Formatter Discovery (Zero `/proc/self/exe` Sibling Probe)
# ---------------------------------------------------------------------------


def _fmt_is_executable_file(path: String) -> Bool:
    if path.byte_length() == 0 or _fmt_contains_nul(path) or not isfile(path):
        return False
    var p = path.copy()
    var rc = external_call["access", c_int](p.as_c_string_span(), c_int(1))
    _fmt_keep_alive_imm(
        ImmOpaquePointer[ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(p.as_bytes().unsafe_ptr())
        )
    )
    return rc == 0


def _fmt_find_on_path(name: String) -> Optional[String]:
    if name.byte_length() == 0:
        return None
    var path_env = posix_getenv("PATH")
    if path_env.byte_length() == 0:
        return None
    var bs = path_env.as_bytes()
    var n = len(bs)
    var s = 0
    while s <= n:
        var e = s
        while e < n and bs[e] != UInt8(ord(":")):
            e += 1
        if e > s:
            var dir_str = String(StringSpan(unsafe_from_utf8=bs[s:e]))
            var cand = join(dir_str, name)
            if _fmt_is_executable_file(cand):
                return cand^
        s = e + 1
    return None


def _fmt_sibling_mblack(bin_path: String) -> Optional[String]:
    if bin_path.byte_length() == 0:
        return None
    var d = dirname(bin_path)
    if d.byte_length() == 0:
        return None
    var cand = join(d, "mblack")
    if _fmt_is_executable_file(cand):
        return cand^
    return None


def discover_mojo_formatter(
    configured_mojo_path: String, mojo_path: String
) -> Tuple[String, String]:
    """Discover formatter binary returning `(path, kind)` where `kind` is `"mblack"`, `"mojo"`, or `"none"`.

    Intentionally does NOT probe `/proc/self/exe` sibling `.pixi` directories so
    minimal-`PATH` environments genuinely exercise the lossless CST fallback.
    """
    var cfg_mojo_fallback = String("")

    # 1. Explicit configured path (mblack binary, mojo binary, directory, or PATH command).
    if configured_mojo_path.byte_length() > 0 and not _fmt_contains_nul(
        configured_mojo_path
    ):
        var norm_cfg = safe_normpath(configured_mojo_path)
        if "/" in configured_mojo_path:
            if _fmt_is_executable_file(norm_cfg):
                if basename(norm_cfg) == "mblack":
                    return (norm_cfg^, String("mblack"))
                if case .some(sib) = _fmt_sibling_mblack(norm_cfg):
                    return (sib.copy(), String("mblack"))
                cfg_mojo_fallback = norm_cfg.copy()
            elif isdir(norm_cfg):
                var bm = join(norm_cfg, "bin", "mblack")
                if _fmt_is_executable_file(bm):
                    return (bm^, String("mblack"))
                var dm = join(norm_cfg, "mblack")
                if _fmt_is_executable_file(dm):
                    return (dm^, String("mblack"))
                var bmojo = join(norm_cfg, "bin", "mojo")
                if _fmt_is_executable_file(bmojo):
                    cfg_mojo_fallback = bmojo.copy()
                var dmojo = join(norm_cfg, "mojo")
                if (
                    cfg_mojo_fallback.byte_length() == 0
                    and _fmt_is_executable_file(dmojo)
                ):
                    cfg_mojo_fallback = dmojo.copy()
        else:
            if case .some(found) = _fmt_find_on_path(configured_mojo_path):
                if basename(found) == "mblack":
                    return (found.copy(), String("mblack"))
                if case .some(sib) = _fmt_sibling_mblack(found):
                    return (sib.copy(), String("mblack"))
                cfg_mojo_fallback = found.copy()

    # 2. Caller-provided workspace `mojo_path` sibling `mblack`.
    if mojo_path.byte_length() > 0 and not _fmt_contains_nul(mojo_path):
        var norm_mojo = safe_normpath(mojo_path)
        if case .some(sib) = _fmt_sibling_mblack(norm_mojo):
            return (sib.copy(), String("mblack"))
        if cfg_mojo_fallback.byte_length() == 0 and _fmt_is_executable_file(
            norm_mojo
        ):
            cfg_mojo_fallback = norm_mojo.copy()

    # 3. `mblack` on `PATH`.
    if case .some(mb) = _fmt_find_on_path(String("mblack")):
        return (mb.copy(), String("mblack"))

    # 4. Configured/discovered `mojo`, or `mojo` on `PATH` (temp-file `mojo format`).
    if cfg_mojo_fallback.byte_length() > 0:
        return (cfg_mojo_fallback^, String("mojo"))
    if case .some(mj) = _fmt_find_on_path(String("mojo")):
        return (mj.copy(), String("mojo"))

    # 5. Lossless CST fallback.
    return (String(""), String("none"))


# ---------------------------------------------------------------------------
# 2. Bounded `poll()`-Multiplexed Non-Blocking `posix_spawnp` Runner
# ---------------------------------------------------------------------------


@inline(.always)
def _fmt_ignore_sigpipe():
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        _ = external_call["signal", UInt](_FMT_SIGPIPE, UInt(1))


@inline(.always)
def _fmt_set_cloexec(fd: c_int) -> c_int:
    return fcntl(fd, _FMT_F_SETFD, _FMT_FD_CLOEXEC)


@inline(.always)
def _fmt_close_fd(mut fd: c_int):
    if fd >= 0:
        _ = sys_close(fd)
        fd = -1


@inline(.always)
def _fmt_pipe(fds: MutPointer[c_int, MutUnsafeUntrackedOrigin]) -> c_int:
    return external_call["pipe", c_int](fds)


@inline(.always)
def _fmt_waitpid(
    pid: c_int,
    status: MutPointer[c_int, MutUnsafeUntrackedOrigin],
    options: c_int,
) -> c_int:
    return external_call["waitpid", c_int](pid, status, options)


@inline(.always)
def _fmt_kill(pid: c_int, sig: c_int) -> c_int:
    return external_call["kill", c_int](pid, sig)


def _fmt_get_host_environ() -> (
    Optional[ImmOpaquePointer[ImmUnsafeUntrackedOrigin]]
):
    comptime if CompilationTarget.is_macos():
        var envpp = external_call[
            "_NSGetEnviron",
            Optional[
                MutPointer[
                    Optional[ImmOpaquePointer[ImmUnsafeUntrackedOrigin]],
                    MutUnsafeUntrackedOrigin,
                ]
            ],
        ]()
        if case .some(p) = envpp:
            return p[]
        return None
    elif CompilationTarget.is_linux():
        var sym_name = String("environ\0")
        var sym = external_call[
            "dlsym",
            Optional[
                MutPointer[
                    Optional[ImmOpaquePointer[ImmUnsafeUntrackedOrigin]],
                    MutUnsafeUntrackedOrigin,
                ]
            ],
        ](
            Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]](),
            sym_name.unsafe_ptr(),
        )
        _ = sym_name
        if case .some(p) = sym:
            return p[]
        return None
    else:
        return None


def _fmt_poll_fds(
    pfds_ptr: MutOpaquePointer[_], nfds: Int, timeout_ms: c_int
) -> c_int:
    comptime if CompilationTarget.is_macos():
        return external_call["poll", c_int](pfds_ptr, c_uint(nfds), timeout_ms)
    else:
        return external_call["poll", c_int](
            pfds_ptr, c_size_t(nfds), timeout_ms
        )


def _fmt_kill_and_reap(pid: c_int):
    if pid <= 0:
        return
    _ = _fmt_kill(pid, _FMT_SIGKILL)
    var st = c_int(0)
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    while True:
        var wrc = _fmt_waitpid(pid, st_ptr, c_int(0))
        if wrc >= 0:
            break
        if errno_val() != _FMT_EINTR:
            break


def _fmt_bytes_to_string(buf: List[UInt8]) -> String:
    if len(buf) == 0:
        return String("")
    return String(from_utf8_lossy=buf)


def _fmt_run_bounded_subprocess(
    program: String,
    args: List[String],
    stdin_text: String,
    pipe_stdin: Bool,
    timeout_ms: Int,
    max_output_bytes: Int,
    cancel: CancelToken,
) -> Tuple[Bool, Int, String, String]:
    """Run subprocess via `posix_spawnp` with interleaved `POLLOUT`/`POLLIN`, timeout, byte cap, and `CancelToken`.

    Returns `(ok, exit_code, stdout_text, stderr_text)`.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        _log_fmt_warn("spawn", String("unsupported platform for subprocess"))
        return (False, -1, String(""), String("unsupported platform"))

    if cancel.is_cancelled():
        return (False, -1, String(""), String("cancelled"))
    if program.byte_length() == 0 or _fmt_contains_nul(program):
        return (False, -1, String(""), String("invalid program"))

    _fmt_ignore_sigpipe()

    var fa_buf = Array[UInt64, 16](fill=UInt64(0))
    var fa_ptr = (
        fa_buf.unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    if external_call["posix_spawn_file_actions_init", c_int](fa_ptr) != 0:
        _log_fmt_warn("spawn", String("posix_spawn_file_actions_init failed"))
        return (False, -1, String(""), String("fa_init failed"))

    var stdin_parent: c_int = -1
    var stdin_child: c_int = -1
    var stdout_parent: c_int = -1
    var stdout_child: c_int = -1
    var stderr_parent: c_int = -1
    var stderr_child: c_int = -1
    var dev_null = String("/dev/null\0")
    var setup_ok = True

    if pipe_stdin:
        var fds = Array[c_int, 2](fill=c_int(-1))
        if (
            _fmt_pipe(
                fds.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            != 0
        ):
            setup_ok = False
        else:
            stdin_child = fds[0]
            stdin_parent = fds[1]
            _ = _fmt_set_cloexec(stdin_child)
            _ = _fmt_set_cloexec(stdin_parent)
            _ = set_nonblocking(stdin_parent)
            if (
                external_call["posix_spawn_file_actions_adddup2", c_int](
                    fa_ptr, stdin_child, _FMT_STDIN_FILENO
                )
                != 0
                or external_call["posix_spawn_file_actions_addclose", c_int](
                    fa_ptr, stdin_parent
                )
                != 0
            ):
                setup_ok = False
            elif stdin_child != _FMT_STDIN_FILENO:
                _ = external_call["posix_spawn_file_actions_addclose", c_int](
                    fa_ptr, stdin_child
                )
    else:
        if (
            external_call["posix_spawn_file_actions_addopen", c_int](
                fa_ptr,
                _FMT_STDIN_FILENO,
                dev_null.unsafe_ptr(),
                O_RDONLY,
                c_int(0),
            )
            != 0
        ):
            setup_ok = False

    if setup_ok:
        var fds = Array[c_int, 2](fill=c_int(-1))
        if (
            _fmt_pipe(
                fds.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            != 0
        ):
            setup_ok = False
        else:
            stdout_parent = fds[0]
            stdout_child = fds[1]
            _ = _fmt_set_cloexec(stdout_parent)
            _ = _fmt_set_cloexec(stdout_child)
            _ = set_nonblocking(stdout_parent)
            if (
                external_call["posix_spawn_file_actions_adddup2", c_int](
                    fa_ptr, stdout_child, _FMT_STDOUT_FILENO
                )
                != 0
                or external_call["posix_spawn_file_actions_addclose", c_int](
                    fa_ptr, stdout_parent
                )
                != 0
            ):
                setup_ok = False
            elif stdout_child != _FMT_STDOUT_FILENO:
                _ = external_call["posix_spawn_file_actions_addclose", c_int](
                    fa_ptr, stdout_child
                )

    if setup_ok:
        var fds = Array[c_int, 2](fill=c_int(-1))
        if (
            _fmt_pipe(
                fds.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            != 0
        ):
            setup_ok = False
        else:
            stderr_parent = fds[0]
            stderr_child = fds[1]
            _ = _fmt_set_cloexec(stderr_parent)
            _ = _fmt_set_cloexec(stderr_child)
            _ = set_nonblocking(stderr_parent)
            if (
                external_call["posix_spawn_file_actions_adddup2", c_int](
                    fa_ptr, stderr_child, _FMT_STDERR_FILENO
                )
                != 0
                or external_call["posix_spawn_file_actions_addclose", c_int](
                    fa_ptr, stderr_parent
                )
                != 0
            ):
                setup_ok = False
            elif stderr_child != _FMT_STDERR_FILENO:
                _ = external_call["posix_spawn_file_actions_addclose", c_int](
                    fa_ptr, stderr_child
                )

    if not setup_ok:
        _ = external_call["posix_spawn_file_actions_destroy", c_int](fa_ptr)
        _fmt_close_fd(stdin_parent)
        _fmt_close_fd(stdin_child)
        _fmt_close_fd(stdout_parent)
        _fmt_close_fd(stdout_child)
        _fmt_close_fd(stderr_parent)
        _fmt_close_fd(stderr_child)
        _ = dev_null
        _ = fa_buf
        _log_fmt_warn("spawn", String("pipe/file_actions setup failed"))
        return (False, -1, String(""), String("pipe setup failed"))

    var owned_args = List[String](capacity=len(args) + 1)
    owned_args.append(String(program, "\0"))
    for i in range(len(args)):
        owned_args.append(String(args[i], "\0"))
    var argv_ptrs = List[Optional[ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]]](
        capacity=len(owned_args) + 1
    )
    for i in range(len(owned_args)):
        argv_ptrs.append(
            Optional(
                owned_args[i]
                .unsafe_ptr()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
        )
    argv_ptrs.append(None)

    var envp = _fmt_get_host_environ()
    var prog_c = String(program, "\0")
    var child_pid = c_int(0)
    var null_attr = Optional[ImmOpaquePointer[ImmUnsafeUntrackedOrigin]]()

    var spawn_rc = external_call["posix_spawnp", c_int](
        Pointer(to=child_pid).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        prog_c.unsafe_ptr(),
        Optional(fa_ptr.unsafe_mut_cast[False]()),
        null_attr,
        argv_ptrs.unsafe_ptr(),
        envp,
    )

    _ = external_call["posix_spawn_file_actions_destroy", c_int](fa_ptr)
    _ = prog_c
    _ = owned_args
    _ = argv_ptrs
    _ = dev_null
    _ = fa_buf

    _fmt_close_fd(stdin_child)
    _fmt_close_fd(stdout_child)
    _fmt_close_fd(stderr_child)

    if spawn_rc != 0:
        _fmt_close_fd(stdin_parent)
        _fmt_close_fd(stdout_parent)
        _fmt_close_fd(stderr_parent)
        _log_fmt_warn(
            "spawn",
            String("posix_spawnp failed for ", program, " rc=", spawn_rc),
        )
        return (False, -1, String(""), String("spawn failed"))

    var eff_timeout_ms = timeout_ms if timeout_ms > 0 else FORMAT_TIMEOUT_MS
    var deadline_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC) + UInt64(
        eff_timeout_ms
    ) * UInt64(1_000_000)

    var in_bs = stdin_text.as_bytes()
    var in_len = len(in_bs)
    var write_off = 0
    if pipe_stdin and in_len == 0:
        _fmt_close_fd(stdin_parent)

    var stdout_buf = List[UInt8]()
    var stderr_buf = List[UInt8]()
    var stderr_drained_bytes = 0
    var chunk = List[UInt8](length=FORMAT_READ_CHUNK, fill=UInt8(0))
    var aborted = False
    var abort_reason = String("")

    while stdin_parent >= 0 or stdout_parent >= 0 or stderr_parent >= 0:
        if cancel.is_cancelled():
            aborted = True
            abort_reason = String("cancelled")
            break
        var now_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC)
        if now_ns >= deadline_ns:
            aborted = True
            abort_reason = String("timeout")
            break
        var rem_ms = Int((deadline_ns - now_ns) // UInt64(1_000_000))
        var tick = FORMAT_POLL_TICK_MS
        if rem_ms < Int(tick):
            tick = c_int(rem_ms if rem_ms > 0 else 1)

        var pfds = Array[_FmtPollFd, 3](fill=_FmtPollFd())
        var idx_in = -1
        var idx_out = -1
        var idx_err = -1
        var nfds = 0
        if stdin_parent >= 0:
            idx_in = nfds
            pfds[nfds] = _FmtPollFd(stdin_parent, POLLOUT, Int16(0))
            nfds += 1
        if stdout_parent >= 0:
            idx_out = nfds
            pfds[nfds] = _FmtPollFd(stdout_parent, POLLIN, Int16(0))
            nfds += 1
        if stderr_parent >= 0:
            idx_err = nfds
            pfds[nfds] = _FmtPollFd(stderr_parent, POLLIN, Int16(0))
            nfds += 1

        var prc = _fmt_poll_fds(
            pfds.unsafe_ptr().unsafe_bitcast[NoneType](), nfds, tick
        )
        if prc < 0:
            var perr = errno_val()
            if perr == _FMT_EINTR:
                continue
            aborted = True
            abort_reason = String("poll errno=", perr)
            break
        if prc == 0:
            continue

        if idx_in >= 0 and stdin_parent >= 0:
            var rev = pfds[idx_in].revents
            if (rev & (POLLERR | POLLHUP)) != 0 and (rev & POLLOUT) == 0:
                _fmt_close_fd(stdin_parent)
            elif (rev & POLLOUT) != 0:
                while write_off < in_len:
                    var rem = in_len - write_off
                    var to_write = (
                        rem if rem < FORMAT_WRITE_CHUNK else FORMAT_WRITE_CHUNK
                    )
                    var wptr = in_bs.unsafe_ptr().unsafe_offset(write_off)
                    var wn = Int(
                        external_call["write", c_ssize_t](
                            stdin_parent, wptr, c_size_t(to_write)
                        )
                    )
                    if wn > 0:
                        write_off += wn
                        continue
                    if wn == 0:
                        break
                    var werr = errno_val()
                    if werr == _FMT_EINTR:
                        continue
                    if werr == _FMT_EAGAIN:
                        break
                    # EPIPE or closed reader: stop feeding stdin, keep draining stdout/stderr.
                    if werr != _FMT_EPIPE:
                        _log_fmt_warn(
                            "spawn.write",
                            String("stdin write errno=", werr),
                        )
                    _fmt_close_fd(stdin_parent)
                    break
                if write_off >= in_len:
                    _fmt_close_fd(stdin_parent)

        if idx_out >= 0 and stdout_parent >= 0:
            var rev = pfds[idx_out].revents
            if (rev & (POLLIN | POLLHUP | POLLERR)) != 0:
                while True:
                    var rn = Int(
                        external_call["read", c_ssize_t](
                            stdout_parent,
                            chunk.unsafe_ptr(),
                            c_size_t(FORMAT_READ_CHUNK),
                        )
                    )
                    if rn > 0:
                        if len(stdout_buf) + rn > max_output_bytes:
                            aborted = True
                            abort_reason = String("stdout cap exceeded")
                            break
                        for bi in range(rn):
                            stdout_buf.append(chunk[bi])
                        continue
                    if rn == 0:
                        _fmt_close_fd(stdout_parent)
                        break
                    var rerr = errno_val()
                    if rerr == _FMT_EINTR:
                        continue
                    if rerr == _FMT_EAGAIN:
                        break
                    _log_fmt_warn(
                        "spawn.read", String("stdout read errno=", rerr)
                    )
                    _fmt_close_fd(stdout_parent)
                    break
            if aborted:
                break

        if idx_err >= 0 and stderr_parent >= 0:
            var rev = pfds[idx_err].revents
            if (rev & (POLLIN | POLLHUP | POLLERR)) != 0:
                while True:
                    var rn = Int(
                        external_call["read", c_ssize_t](
                            stderr_parent,
                            chunk.unsafe_ptr(),
                            c_size_t(FORMAT_READ_CHUNK),
                        )
                    )
                    if rn > 0:
                        stderr_drained_bytes += rn
                        if stderr_drained_bytes > max_output_bytes:
                            aborted = True
                            abort_reason = String("stderr cap exceeded")
                            break
                        if len(stderr_buf) < FORMAT_MAX_STDERR_CAPTURE:
                            var take_n = min(
                                rn, FORMAT_MAX_STDERR_CAPTURE - len(stderr_buf)
                            )
                            for bi in range(take_n):
                                stderr_buf.append(chunk[bi])
                        continue
                    if rn == 0:
                        _fmt_close_fd(stderr_parent)
                        break
                    var rerr = errno_val()
                    if rerr == _FMT_EINTR:
                        continue
                    if rerr == _FMT_EAGAIN:
                        break
                    _log_fmt_warn(
                        "spawn.read", String("stderr read errno=", rerr)
                    )
                    _fmt_close_fd(stderr_parent)
                    break
            if aborted:
                break

    _fmt_close_fd(stdin_parent)
    _fmt_close_fd(stdout_parent)
    _fmt_close_fd(stderr_parent)

    if aborted:
        _fmt_kill_and_reap(child_pid)
        if abort_reason != "cancelled":
            _log_fmt_warn("spawn", String(program, " aborted: ", abort_reason))
        return (False, -1, String(""), abort_reason^)

    var status = c_int(0)
    var status_ptr = Pointer(to=status).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    while True:
        if cancel.is_cancelled():
            _fmt_kill_and_reap(child_pid)
            return (False, -1, String(""), String("cancelled"))
        var now_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC)
        if now_ns >= deadline_ns:
            _fmt_kill_and_reap(child_pid)
            _log_fmt_warn("spawn", String(program, " waitpid timeout"))
            return (False, -1, String(""), String("timeout"))
        var wrc = _fmt_waitpid(child_pid, status_ptr, _FMT_WNOHANG)
        if wrc == child_pid:
            break
        if wrc < 0:
            var werr = errno_val()
            if werr == _FMT_EINTR:
                continue
            _log_fmt_warn("spawn", String("waitpid errno=", werr))
            return (False, -1, String(""), String("waitpid error"))
        var sleep_pfds = Array[_FmtPollFd, 1](fill=_FmtPollFd())
        _ = _fmt_poll_fds(
            sleep_pfds.unsafe_ptr().unsafe_bitcast[NoneType](), 0, c_int(10)
        )

    var raw_st = Int(status)
    var sig = raw_st & 0x7F
    if sig != 0:
        _log_fmt_warn("spawn", String(program, " killed by signal ", sig))
        return (
            False,
            128 + sig,
            String(""),
            _fmt_bytes_to_string(stderr_buf),
        )
    var exit_code = (raw_st >> 8) & 0xFF
    return (
        True,
        exit_code,
        _fmt_bytes_to_string(stdout_buf),
        _fmt_bytes_to_string(stderr_buf),
    )


def _fmt_run_mblack(
    formatter_path: String,
    src: String,
    line_length: Int,
    cancel: CancelToken,
) -> Tuple[Bool, String]:
    var args = List[String]()
    args.append(String("--fast"))
    args.append(String("-t"))
    args.append(String("mojo"))
    args.append(String("--quiet"))
    if line_length > 0:
        args.append(String("-l"))
        args.append(String(line_length))
    args.append(String("-"))
    var res = _fmt_run_bounded_subprocess(
        formatter_path,
        args,
        src,
        True,
        FORMAT_TIMEOUT_MS,
        FORMAT_MAX_OUTPUT_BYTES,
        cancel,
    )
    if not res[0]:
        return (False, String(""))
    if res[1] != 0:
        if res[1] == 123:
            _log_fmt_warn(
                "mblack",
                String(
                    "parse error (rc=123), keeping buffer untouched: ", res[3]
                ),
            )
        else:
            _log_fmt_warn(
                "mblack",
                String("non-zero exit rc=", res[1], " stderr=", res[3]),
            )
        return (False, String(""))
    return (True, res[2].copy())


def _fmt_temp_dir() -> String:
    var tmp_env = posix_getenv("TMPDIR")
    if tmp_env.byte_length() > 0 and not _fmt_contains_nul(tmp_env):
        return safe_normpath(tmp_env)
    var cdir = default_cache_dir()
    if cdir.byte_length() > 0:
        try:
            ensure_dir_all(cdir)
            return cdir.copy()
        except err:
            _log_fmt_warn(
                "tempfile",
                String("ensure_dir_all failed for ", cdir, ": ", err),
            )
    return String(".")


def _fmt_run_mojo_format(
    formatter_path: String,
    src: String,
    line_length: Int,
    cancel: CancelToken,
) -> Tuple[Bool, String]:
    var tdir = _fmt_temp_dir()
    var tmp_path = join(
        tdir,
        String("mo_lsp_fmt_", posix_getpid(), "_", perf_counter_ns(), ".mojo"),
    )
    try:
        with open(tmp_path, "w") as f:
            f.write(src)
    except err:
        _log_fmt_warn(
            "mojo_format",
            String("failed to write temp file ", tmp_path, ": ", err),
        )
        try:
            if isfile(tmp_path):
                remove(tmp_path)
        except rm_err:
            _log_fmt_warn(
                "mojo_format",
                String(
                    "failed to remove partial temp file ",
                    tmp_path,
                    ": ",
                    rm_err,
                ),
            )
        return (False, String(""))

    var args = List[String]()
    args.append(String("format"))
    args.append(String("-q"))
    if line_length > 0:
        args.append(String("-l"))
        args.append(String(line_length))
    args.append(tmp_path.copy())

    var res = _fmt_run_bounded_subprocess(
        formatter_path,
        args,
        String(""),
        False,
        FORMAT_TIMEOUT_MS,
        FORMAT_MAX_OUTPUT_BYTES,
        cancel,
    )
    var formatted = String("")
    var read_ok = False
    if res[0] and res[1] == 0:
        try:
            with open(tmp_path, "r") as f:
                formatted = f.read()
            read_ok = True
        except err:
            _log_fmt_warn(
                "mojo_format",
                String(
                    "failed to read formatted temp file ", tmp_path, ": ", err
                ),
            )
    elif res[0] and res[1] != 0:
        _log_fmt_warn(
            "mojo_format",
            String("non-zero exit rc=", res[1], " stderr=", res[3]),
        )

    try:
        remove(tmp_path)
    except err:
        _log_fmt_warn(
            "mojo_format",
            String("failed to remove temp file ", tmp_path, ": ", err),
        )
    if not read_ok:
        return (False, String(""))
    return (True, formatted^)


# ---------------------------------------------------------------------------
# 3. Line Helpers, Whitespace Normalization & Lossless CST Fallback
# ---------------------------------------------------------------------------


@fieldwise_init
struct _LineSpan(Copyable, ImplicitlyCopyable, Movable):
    var start_b: Int
    var content_end_b: Int
    var full_end_b: Int


def _fmt_split_lines(src: String) -> List[_LineSpan]:
    var out = List[_LineSpan]()
    var bs = src.as_bytes()
    var n = len(bs)
    var s = 0
    while s < n:
        var i = s
        while i < n and bs[i] != UInt8(ord("\n")) and bs[i] != UInt8(ord("\r")):
            i += 1
        var ce = i
        if i < n:
            if (
                bs[i] == UInt8(ord("\r"))
                and i + 1 < n
                and bs[i + 1] == UInt8(ord("\n"))
            ):
                i += 2
            else:
                i += 1
        out.append(_LineSpan(s, ce, i))
        s = i
    return out^


@always_inline
def _fmt_is_hws(b: UInt8) -> Bool:
    return b == UInt8(ord(" ")) or b == UInt8(ord("\t"))


@always_inline
def _fmt_is_eol(b: UInt8) -> Bool:
    return b == UInt8(ord("\n")) or b == UInt8(ord("\r"))


@always_inline
def _fmt_ascii_lower(b: UInt8) -> UInt8:
    if b >= UInt8(ord("A")) and b <= UInt8(ord("Z")):
        return b + UInt8(32)
    return b


@always_inline
def _fmt_is_ident_start(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or b == UInt8(ord("_"))
        or b >= UInt8(0x80)
    )


@always_inline
def _fmt_is_ident_char(b: UInt8) -> Bool:
    return _fmt_is_ident_start(b) or (
        b >= UInt8(ord("0")) and b <= UInt8(ord("9"))
    )


@always_inline
def _fmt_is_quote(b: UInt8) -> Bool:
    return b == UInt8(ord('"')) or b == UInt8(ord("'"))


def _fmt_visual_indent(
    bs: ImmSpan[UInt8, _], ls: Int, le: Int, tab_size: Int
) -> Tuple[Int, Int]:
    """Return `(visual_columns, leading_ws_end_byte)`."""
    var ts = tab_size if tab_size > 0 else 4
    var cols = 0
    var p = ls
    while p < le:
        var b = bs[p]
        if b == UInt8(ord(" ")):
            cols += 1
            p += 1
        elif b == UInt8(ord("\t")):
            cols += ts - (cols % ts)
            p += 1
        else:
            break
    return (cols, p)


def _fmt_make_indent(level: Int, opts: LspFormattingOptions) -> String:
    var out = String("")
    if level <= 0:
        return out^
    if not opts.insert_spaces:
        for _ in range(level):
            out.write("\t")
        return out^
    var spaces = level * (opts.tab_size if opts.tab_size > 0 else 4)
    for _ in range(spaces):
        out.write(" ")
    return out^


def _fmt_make_indent_cols(cols: Int, opts: LspFormattingOptions) -> String:
    var out = String("")
    if cols <= 0:
        return out^
    var ts = opts.tab_size if opts.tab_size > 0 else 4
    if not opts.insert_spaces:
        var tabs = cols // ts
        var rem = cols % ts
        for _ in range(tabs):
            out.write("\t")
        for _ in range(rem):
            out.write(" ")
        return out^
    for _ in range(cols):
        out.write(" ")
    return out^


def _fmt_is_line_inside_ml_string(
    spans: List[Tuple[Int, Int]], line_start: Int
) -> Bool:
    """Return True if `line_start` is strictly inside a multiline string span (`sp[0] < line_start < sp[1]`).
    """
    var lo = 0
    var hi = len(spans)
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        var sp = spans[mid]
        if line_start <= sp[0]:
            hi = mid
        elif line_start >= sp[1]:
            lo = mid + 1
        else:
            return True
    return False


def _fmt_is_line_inside_ml_string_closed(
    spans: List[Tuple[Int, Int]], closed: List[Bool], line_start: Int
) -> Bool:
    """Return True if `line_start` is inside a multiline string span, including the EOF line of an unclosed span.
    """
    var lo = 0
    var hi = len(spans)
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        var sp = spans[mid]
        var is_closed = closed[mid] if mid < len(closed) else True
        if line_start <= sp[0]:
            hi = mid
        elif line_start > sp[1] or (line_start == sp[1] and is_closed):
            lo = mid + 1
        else:
            return True
    return False



def _fmt_apply_formatting_options(
    text: String, opts: LspFormattingOptions, normalize_4sp_indent: Bool
) -> String:
    """Apply `trim_trailing_whitespace`, `trim_final_newlines`, `insert_final_newline`, and optional indent style.
    """
    if text.byte_length() == 0:
        return text.copy()
    var bs = text.as_bytes()
    var n = len(bs)
    var ml_idx = build_ml_spans_index(bs, n)
    ref ml_spans = ml_idx.spans
    var lines = _fmt_split_lines(text)
    var reindent_4sp = normalize_4sp_indent and (
        not opts.insert_spaces or opts.tab_size != 4
    )

    var out_lines = List[String](capacity=len(lines))
    for i in range(len(lines)):
        var sp = lines[i]
        var eol = String(text[byte = sp.content_end_b : sp.full_end_b])
        if _fmt_is_line_inside_ml_string(ml_spans, sp.start_b):
            out_lines.append(String(text[byte = sp.start_b : sp.full_end_b]))
            continue
        var ws_info = _fmt_visual_indent(bs, sp.start_b, sp.content_end_b, 4)
        var body_s = ws_info[1]
        var body_e = sp.content_end_b
        if opts.trim_trailing_whitespace:
            while body_e > body_s and _fmt_is_hws(bs[body_e - 1]):
                body_e -= 1
        var lead = String(text[byte = sp.start_b : body_s])
        if body_s == body_e:
            if opts.trim_trailing_whitespace:
                lead = String("")
        elif reindent_4sp and ws_info[0] > 0:
            var levels = ws_info[0] // 4
            var rem = ws_info[0] % 4
            lead = _fmt_make_indent(levels, opts)
            for _ in range(rem):
                lead.write(" ")
        out_lines.append(String(lead, text[byte=body_s:body_e], eol))

    if opts.trim_final_newlines:
        var keep = len(out_lines)
        while keep > 0:
            ref ln = out_lines[keep - 1]
            var lbs = ln.as_bytes()
            var has_content = False
            for k in range(len(lbs)):
                if not _fmt_is_eol(lbs[k]) and not _fmt_is_hws(lbs[k]):
                    has_content = True
                    break
            if has_content:
                break
            keep -= 1
        while len(out_lines) > keep:
            _ = out_lines.pop()

    var out = String("")
    for i in range(len(out_lines)):
        out.write(out_lines[i])

    if opts.insert_final_newline and out.byte_length() > 0:
        var obs = out.as_bytes()
        if obs[len(obs) - 1] != UInt8(ord("\n")):
            out.write("\n")
    elif opts.trim_final_newlines and not opts.insert_final_newline:
        var obs = out.as_bytes()
        var end = len(obs)
        while end > 0 and _fmt_is_eol(obs[end - 1]):
            end -= 1
        if end < len(obs):
            var trimmed_out = String(out[byte=0:end])
            out = trimmed_out^

    return out^



# ---------------------------------------------------------------------------
# 4. Minimal Line-Diff `TextEdit[]` Builder
# ---------------------------------------------------------------------------


def _fmt_line_slice(text: String, lines: List[_LineSpan], idx: Int) -> String:
    var sp = lines[idx]
    return String(text[byte = sp.start_b : sp.full_end_b])


def _fmt_make_hunk_edit(
    orig: String,
    orig_lines: List[_LineSpan],
    orig_li: FileLineIndex,
    fmt: String,
    fmt_lines: List[_LineSpan],
    o_s: Int,
    o_e: Int,
    f_s: Int,
    f_e: Int,
) -> LspTextEdit:
    var start_b = (
        orig_lines[o_s].start_b if o_s < len(orig_lines) else orig.byte_length()
    )
    var end_b = orig_lines[o_e - 1].full_end_b if o_e > o_s else start_b
    var rng = orig_li.utf16_range(orig, UInt32(start_b), UInt32(end_b))
    var new_text = String("")
    if f_e > f_s:
        var ns = fmt_lines[f_s].start_b
        var ne = fmt_lines[f_e - 1].full_end_b
        new_text = String(fmt[byte=ns:ne])
    return LspTextEdit(rng, new_text^)


def _fmt_emit_segment_hunks(
    orig: String,
    olines: List[_LineSpan],
    orig_li: FileLineIndex,
    fmt: String,
    flines: List[_LineSpan],
    o_start: Int,
    o_end: Int,
    f_start: Int,
    f_end: Int,
    mut out: List[LspTextEdit],
):
    """Emit minimal hunks for `[o_start, o_end)` vs `[f_start, f_end)` via bounded lookahead."""
    var oi = o_start
    var fi = f_start
    var hunk_os = oi
    var hunk_fs = fi
    var in_hunk = False

    while oi < o_end or fi < f_end:
        if (
            oi < o_end
            and fi < f_end
            and _fmt_line_slice(orig, olines, oi)
            == _fmt_line_slice(fmt, flines, fi)
        ):
            if in_hunk:
                out.append(
                    _fmt_make_hunk_edit(
                        orig,
                        olines,
                        orig_li,
                        fmt,
                        flines,
                        hunk_os,
                        oi,
                        hunk_fs,
                        fi,
                    )
                )
                in_hunk = False
            oi += 1
            fi += 1
            continue

        if not in_hunk:
            hunk_os = oi
            hunk_fs = fi
            in_hunk = True

        # Search for nearest matching anchor line within bounded window.
        var best_d = FORMAT_DIFF_LOOKAHEAD * 4
        var best_ao = -1
        var best_af = -1
        var o_lim = min(o_end, oi + FORMAT_DIFF_LOOKAHEAD)
        var f_lim = min(f_end, fi + FORMAT_DIFF_LOOKAHEAD)
        for ao in range(oi, o_lim):
            var oline = _fmt_line_slice(orig, olines, ao)
            for af in range(fi, f_lim):
                var d = (ao - oi) + (af - fi)
                if d >= best_d or d == 0:
                    continue
                if oline == _fmt_line_slice(fmt, flines, af):
                    best_d = d
                    best_ao = ao
                    best_af = af
        if best_ao >= 0:
            out.append(
                _fmt_make_hunk_edit(
                    orig,
                    olines,
                    orig_li,
                    fmt,
                    flines,
                    hunk_os,
                    best_ao,
                    hunk_fs,
                    best_af,
                )
            )
            in_hunk = False
            oi = best_ao + 1
            fi = best_af + 1
        else:
            oi = o_end
            fi = f_end

    if in_hunk:
        out.append(
            _fmt_make_hunk_edit(
                orig,
                olines,
                orig_li,
                fmt,
                flines,
                hunk_os,
                o_end,
                hunk_fs,
                f_end,
            )
        )


def _fmt_find_unique_anchors(
    orig: String,
    olines: List[_LineSpan],
    fmt: String,
    flines: List[_LineSpan],
    o_start: Int,
    o_end: Int,
    f_start: Int,
    f_end: Int,
) -> List[Tuple[Int, Int]]:
    """Compute patience LIS anchors from lines unique to both `[o_start, o_end)` and `[f_start, f_end)`."""
    var anchors = List[Tuple[Int, Int]]()
    var o_len = o_end - o_start
    var f_len = f_end - f_start
    if o_len <= 0 or f_len <= 0:
        return anchors^

    var o_map = Dict[String, Int]()
    for oi in range(o_start, o_end):
        var key = _fmt_line_slice(orig, olines, oi)
        if case .some(_) = o_map.find(key):
            o_map[key] = -1
        else:
            o_map[key] = oi

    var f_map = Dict[String, Int]()
    for fi in range(f_start, f_end):
        var key = _fmt_line_slice(fmt, flines, fi)
        if case .some(_) = f_map.find(key):
            f_map[key] = -1
        else:
            f_map[key] = fi

    var pairs = List[Tuple[Int, Int]]()
    for oi in range(o_start, o_end):
        var key = _fmt_line_slice(orig, olines, oi)
        if case .some(o_idx) = o_map.find(key):
            if o_idx < 0:
                continue
            if case .some(f_idx) = f_map.find(key):
                if f_idx >= 0:
                    pairs.append((o_idx, f_idx))

    var k = len(pairs)
    if k == 0:
        return anchors^

    # Longest strictly increasing subsequence on `pairs[i][1]` (`O(k log k)`).
    var tails = List[Int](capacity=k)
    var prev = List[Int](capacity=k)
    for _ in range(k):
        prev.append(-1)

    for i in range(k):
        var fi = pairs[i][1]
        var lo = 0
        var hi = len(tails)
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            if pairs[tails[mid]][1] < fi:
                lo = mid + 1
            else:
                hi = mid
        if lo > 0:
            prev[i] = tails[lo - 1]
        if lo == len(tails):
            tails.append(i)
        else:
            tails[lo] = i

    var rev = List[Tuple[Int, Int]](capacity=len(tails))
    var cur = tails[len(tails) - 1]
    while cur >= 0:
        rev.append(pairs[cur])
        cur = prev[cur]
    for i in range(len(rev) - 1, -1, -1):
        anchors.append(rev[i])
    return anchors^


def _compute_line_hunk_edits(
    orig: String, orig_li: FileLineIndex, fmt: String
) -> List[LspTextEdit]:
    """Build minimal line-aligned `LspTextEdit[]` hunks (`[]` when identical).
    """
    var out = List[LspTextEdit]()
    if orig == fmt:
        return out^

    var olines = _fmt_split_lines(orig)
    var flines = _fmt_split_lines(fmt)
    var on = len(olines)
    var fn_n = len(flines)

    # Common prefix.
    var p = 0
    while (
        p < on
        and p < fn_n
        and _fmt_line_slice(orig, olines, p) == _fmt_line_slice(fmt, flines, p)
    ):
        p += 1
    # Common suffix (non-overlapping with prefix).
    var s = 0
    while (
        p + s < on
        and p + s < fn_n
        and _fmt_line_slice(orig, olines, on - 1 - s)
        == _fmt_line_slice(fmt, flines, fn_n - 1 - s)
    ):
        s += 1

    var o_end = on - s
    var f_end = fn_n - s
    if p == o_end and p == f_end:
        return out^

    var anchors = _fmt_find_unique_anchors(
        orig, olines, fmt, flines, p, o_end, p, f_end
    )
    if len(anchors) == 0:
        _fmt_emit_segment_hunks(
            orig, olines, orig_li, fmt, flines, p, o_end, p, f_end, out
        )
        return out^

    var cur_o = p
    var cur_f = p
    for i in range(len(anchors)):
        var ao = anchors[i][0]
        var af = anchors[i][1]
        if cur_o < ao or cur_f < af:
            _fmt_emit_segment_hunks(
                orig, olines, orig_li, fmt, flines, cur_o, ao, cur_f, af, out
            )
        cur_o = ao + 1
        cur_f = af + 1
    if cur_o < o_end or cur_f < f_end:
        _fmt_emit_segment_hunks(
            orig, olines, orig_li, fmt, flines, cur_o, o_end, cur_f, f_end, out
        )
    return out^


def _fmt_edit_within_range(edit_rng: LspRange, req_rng: LspRange) -> Bool:
    if (
        edit_rng.start.line < req_rng.start.line
        or edit_rng.start.line > req_rng.end.line
    ):
        return False
    if (
        edit_rng.end.line < req_rng.end.line
        or (edit_rng.end.line == req_rng.end.line)
        or (
            edit_rng.end.line == req_rng.end.line + UInt32(1)
            and edit_rng.end.col == UInt32(0)
        )
    ):
        return True
    return False


def _build_fmt_options(
    opts: LspFormattingOptions,
    line_length: Int,
    quote_style: String,
    magic_trailing_comma: Bool,
) -> FormatOptions:
    return FormatOptions(
        line_length=line_length if line_length > 0 else 80,
        tab_size=opts.tab_size if opts.tab_size > 0 else 4,
        insert_spaces=opts.insert_spaces,
        quote_style=quote_style,
        magic_trailing_comma=magic_trailing_comma,
        trim_trailing_whitespace=opts.trim_trailing_whitespace,
        insert_final_newline=opts.insert_final_newline,
        trim_final_newlines=opts.trim_final_newlines,
        safe_verify=True,
    )


def _format_builtin_with_kind(
    src: String,
    opts: LspFormattingOptions,
    line_length: Int,
    quote_style: String,
    magic_trailing_comma: Bool,
    tree_opt: Optional[GreenTree],
    cancel: CancelToken,
) -> Tuple[Bool, String, UInt8]:
    var fopts = _build_fmt_options(
        opts, line_length, quote_style, magic_trailing_comma
    )
    if (
        not fopts.insert_final_newline
        and not fopts.trim_final_newlines
        and src.byte_length() > 0
    ):
        var last_b = src.as_bytes()[src.byte_length() - 1]
        if last_b == UInt8(ord("\n")) or last_b == UInt8(ord("\r")):
            fopts.insert_final_newline = True
    var res: FormatResult
    if case .some(ref t) = tree_opt:
        if t.mode == PARSE_STRUCTURED:
            res = format_tree(src, t, fopts, cancel)
        else:
            res = format_source(src, fopts, cancel)
    else:
        res = format_source(src, fopts, cancel)
    if not res.ok:
        if (
            res.error_kind != FMT_ERR_SYNTAX
            and res.error_kind != FMT_ERR_CANCELLED
        ):
            _log_fmt_warn("builtin", res.error)
        return (False, String(""), res.error_kind)
    return (True, res.text.copy(), UInt8(0))


def _format_subprocess(
    src: String,
    opts: LspFormattingOptions,
    formatter_path: String,
    formatter_kind: String,
    line_length: Int,
    cancel: CancelToken,
) -> Tuple[Bool, String]:
    if formatter_kind == "mblack" and formatter_path.byte_length() > 0:
        var res = _fmt_run_mblack(formatter_path, src, line_length, cancel)
        if not res[0]:
            return (False, String(""))
        var post = _fmt_apply_formatting_options(res[1], opts, True)
        return (True, post^)
    if formatter_kind == "mojo" and formatter_path.byte_length() > 0:
        var res = _fmt_run_mojo_format(formatter_path, src, line_length, cancel)
        if not res[0]:
            return (False, String(""))
        var post = _fmt_apply_formatting_options(res[1], opts, True)
        return (True, post^)
    return (False, String(""))


def _compute_formatted_text(
    src: String,
    opts: LspFormattingOptions,
    formatter_path: String,
    formatter_kind: String,
    line_length: Int,
    cancel: CancelToken,
    tree_opt: Optional[GreenTree] = None,
    quote_style: String = "double",
    magic_trailing_comma: Bool = True,
    backend: String = "",
) -> Tuple[Bool, String]:
    if backend == "builtin":
        var br = _format_builtin_with_kind(
            src,
            opts,
            line_length,
            quote_style,
            magic_trailing_comma,
            tree_opt,
            cancel,
        )
        return (br[0], br[1])
    if backend == "mblack" or backend == "mojo":
        return _format_subprocess(
            src, opts, formatter_path, formatter_kind, line_length, cancel
        )
    if backend == "auto":
        var br = _format_builtin_with_kind(
            src,
            opts,
            line_length,
            quote_style,
            magic_trailing_comma,
            tree_opt,
            cancel,
        )
        if br[0]:
            return (True, br[1])
        # Never fall back to subprocess on syntax error or cancellation.
        if (
            br[2] == FMT_ERR_SYNTAX
            or br[2] == FMT_ERR_CANCELLED
            or cancel.is_cancelled()
        ):
            return (False, String(""))
        return _format_subprocess(
            src, opts, formatter_path, formatter_kind, line_length, cancel
        )
    # Legacy callers (`backend == ""`): explicit `"mblack"` / `"mojo"` uses
    # subprocess; `"none"`, `"cst"`, etc. use in-process `mo_v4.fmt`.
    if (
        formatter_kind == "mblack" or formatter_kind == "mojo"
    ) and formatter_path.byte_length() > 0:
        return _format_subprocess(
            src, opts, formatter_path, formatter_kind, line_length, cancel
        )
    var br = _format_builtin_with_kind(
        src,
        opts,
        line_length,
        quote_style,
        magic_trailing_comma,
        tree_opt,
        cancel,
    )
    return (br[0], br[1])


def _should_use_builtin_for_range(
    backend: String, formatter_path: String, formatter_kind: String
) -> Bool:
    if backend == "builtin" or backend == "auto":
        return True
    if backend == "mblack" or backend == "mojo":
        return False
    return not (
        (formatter_kind == "mblack" or formatter_kind == "mojo")
        and formatter_path.byte_length() > 0
    )


def compute_document_formatting(
    src: String,
    line_index: FileLineIndex,
    opts: LspFormattingOptions,
    formatter_path: String,
    formatter_kind: String,
    line_length: Int = 80,
    cancel: CancelToken = CancelToken.none(),
    tree_opt: Optional[GreenTree] = None,
    quote_style: String = "double",
    magic_trailing_comma: Bool = True,
    backend: String = "",
) -> List[LspTextEdit]:
    """Format full document returning minimal line-diff `LspTextEdit[]` (`[]` on error/cancel/no-op).
    """
    var empty = List[LspTextEdit]()
    if cancel.is_cancelled() or src.byte_length() == 0:
        return empty^
    var res = _compute_formatted_text(
        src,
        opts,
        formatter_path,
        formatter_kind,
        line_length,
        cancel,
        tree_opt=tree_opt,
        quote_style=quote_style,
        magic_trailing_comma=magic_trailing_comma,
        backend=backend,
    )
    if not res[0] or cancel.is_cancelled():
        return empty^
    return _compute_line_hunk_edits(src, line_index, res[1])


def _fmt_reapply_base_indent(
    text: String, base_cols: Int, opts: LspFormattingOptions
) -> String:
    if base_cols <= 0 or text.byte_length() == 0:
        return text.copy()
    var bs = text.as_bytes()
    var ml_idx = build_ml_spans_index(bs, len(bs))
    ref ml_spans = ml_idx.spans
    var lines = _fmt_split_lines(text)
    var prefix = _fmt_make_indent_cols(base_cols, opts)
    var out = String("")
    for i in range(len(lines)):
        var sp = lines[i]
        var eol = String(text[byte = sp.content_end_b : sp.full_end_b])
        if _fmt_is_line_inside_ml_string(ml_spans, sp.start_b):
            out.write(text[byte = sp.start_b : sp.full_end_b])
        elif sp.content_end_b == sp.start_b:
            out.write(eol)
        else:
            out.write(prefix)
            out.write(text[byte = sp.start_b : sp.content_end_b])
            out.write(eol)
    return out^


def _fmt_strip_base_indent(
    slice_text: String, tab_size: Int
) -> Tuple[String, Int]:
    var bs = slice_text.as_bytes()
    var ml_idx = build_ml_spans_index(bs, len(bs))
    ref ml_spans = ml_idx.spans
    var lines = _fmt_split_lines(slice_text)
    var min_cols = -1
    for i in range(len(lines)):
        var sp = lines[i]
        if _fmt_is_line_inside_ml_string(ml_spans, sp.start_b):
            continue
        var ws = _fmt_visual_indent(bs, sp.start_b, sp.content_end_b, tab_size)
        if ws[1] < sp.content_end_b:
            if min_cols < 0 or ws[0] < min_cols:
                min_cols = ws[0]
    if min_cols <= 0:
        return (slice_text.copy(), 0)
    var out = String("")
    for i in range(len(lines)):
        var sp = lines[i]
        if _fmt_is_line_inside_ml_string(ml_spans, sp.start_b):
            out.write(slice_text[byte = sp.start_b : sp.full_end_b])
            continue
        var eol = String(slice_text[byte = sp.content_end_b : sp.full_end_b])
        var ws = _fmt_visual_indent(bs, sp.start_b, sp.content_end_b, tab_size)
        if ws[1] >= sp.content_end_b:
            out.write(eol)
            continue
        var rem_cols = ws[0] - min_cols
        for _ in range(rem_cols):
            out.write(" ")
        out.write(slice_text[byte = ws[1] : sp.content_end_b])
        out.write(eol)
    return (out^, min_cols)


def compute_range_formatting(
    src: String,
    line_index: FileLineIndex,
    rng: LspRange,
    opts: LspFormattingOptions,
    formatter_path: String,
    formatter_kind: String,
    line_length: Int = 80,
    cancel: CancelToken = CancelToken.none(),
    tree_opt: Optional[GreenTree] = None,
    quote_style: String = "double",
    magic_trailing_comma: Bool = True,
    backend: String = "",
) -> List[LspTextEdit]:
    """Format lines covered by `rng`, using CST-scoped `mo_v4.fmt.format_range` when builtin or bounded slice edits for subprocess backends.
    """
    var out = List[LspTextEdit]()
    if cancel.is_cancelled() or src.byte_length() == 0:
        return out^

    var lines = _fmt_split_lines(src)
    var n_lines = len(lines)
    if n_lines == 0:
        return out^
    var s_line = Int(rng.start.line)
    var e_line = Int(rng.end.line)
    var end_col_trimmed = False
    if rng.end.col == UInt32(0) and e_line > s_line:
        e_line -= 1
        end_col_trimmed = True
    if s_line >= n_lines:
        return out^
    if e_line >= n_lines:
        e_line = n_lines - 1
    if e_line < s_line:
        e_line = s_line

    # True CST-scoped range formatting when routing to in-process `mo_v4.fmt`.
    if _should_use_builtin_for_range(backend, formatter_path, formatter_kind):
        var start_b = lines[s_line].start_b
        if case .some(sb_u32) = line_index.try_byte_offset_from_utf16(
            src, LspPosition(UInt32(s_line), rng.start.col)
        ):
            start_b = Int(sb_u32)
        var end_b = lines[e_line].full_end_b
        if not end_col_trimmed and Int(rng.end.line) < n_lines:
            if case .some(eb_u32) = line_index.try_byte_offset_from_utf16(
                src, LspPosition(UInt32(e_line), rng.end.col)
            ):
                end_b = Int(eb_u32)
        if end_b <= start_b:
            return out^

        var fopts = _build_fmt_options(
            opts, line_length, quote_style, magic_trailing_comma
        )
        var use_tree: GreenTree
        if case .some(ref t) = tree_opt:
            if t.mode == PARSE_STRUCTURED:
                use_tree = t.copy()
            else:
                use_tree = parse_source(src, PARSE_STRUCTURED)
        else:
            use_tree = parse_source(src, PARSE_STRUCTURED)
        var rres = format_range(src, use_tree, start_b, end_b, fopts, cancel)
        if cancel.is_cancelled():
            return out^
        if rres.ok:
            return _compute_line_hunk_edits(src, line_index, rres.text)
        if rres.error_kind == FMT_ERR_SYNTAX or rres.error_kind == FMT_ERR_CANCELLED:
            return out^
        _log_fmt_warn("range", rres.error)
        if backend != "auto":
            return out^
        # Non-syntax internal failure in `auto` mode falls through to subprocess if available.

    var slice_start_b = lines[s_line].start_b
    var slice_end_b = lines[e_line].full_end_b
    var src_bs = src.as_bytes()
    var full_ml_idx = build_ml_spans_index(src_bs, len(src_bs))
    var cuts_ml_string = _fmt_is_line_inside_ml_string(
        full_ml_idx.spans, slice_start_b
    ) or _fmt_is_line_inside_ml_string(full_ml_idx.spans, slice_end_b)
    if not cuts_ml_string:
        # Format the line-aligned selected slice directly first so external formatters
        # (e.g. `mblack`) do not insert inter-declaration blank lines outside the range.
        var orig_slice = String(src[byte=slice_start_b:slice_end_b])
        var slice_had_nl = orig_slice.byte_length() > 0 and (
            orig_slice.as_bytes()[orig_slice.byte_length() - 1]
            == UInt8(ord("\n"))
            or orig_slice.as_bytes()[orig_slice.byte_length() - 1]
            == UInt8(ord("\r"))
        )
        var is_at_eof = e_line == n_lines - 1
        var slice_opts = LspFormattingOptions(
            opts.tab_size,
            opts.insert_spaces,
            opts.trim_trailing_whitespace,
            slice_had_nl or (is_at_eof and opts.insert_final_newline),
            opts.trim_final_newlines if is_at_eof else False,
        )
        var stripped = _fmt_strip_base_indent(orig_slice, opts.tab_size)
        var slice_res = _format_subprocess(
            stripped[0],
            slice_opts,
            formatter_path,
            formatter_kind,
            line_length,
            cancel,
        )
        if cancel.is_cancelled():
            return out^
        if slice_res[0]:
            var fmt_slice = _fmt_reapply_base_indent(
                slice_res[1], stripped[1], opts
            )
            if not slice_had_nl and not (
                is_at_eof and opts.insert_final_newline
            ):
                var fbs = fmt_slice.as_bytes()
                if len(fbs) > 0 and fbs[len(fbs) - 1] == UInt8(ord("\n")):
                    var trimmed_slice = String(
                        fmt_slice[byte = 0 : len(fbs) - 1]
                    )
                    fmt_slice = trimmed_slice^
            var slice_li = FileLineIndex(orig_slice)
            var slice_edits = _compute_line_hunk_edits(
                orig_slice, slice_li, fmt_slice
            )
            var line_off = UInt32(s_line)
            for i in range(len(slice_edits)):
                ref ed = slice_edits[i]
                var shifted = LspRange(
                    LspPosition(
                        ed.range.start.line + line_off, ed.range.start.col
                    ),
                    LspPosition(ed.range.end.line + line_off, ed.range.end.col),
                )
                out.append(LspTextEdit(shifted, ed.new_text.copy()))
            return out^

    # Fallback for valid files where the selected slice is a partial fragment.
    var res = _format_subprocess(
        src, opts, formatter_path, formatter_kind, line_length, cancel
    )
    if not res[0] or cancel.is_cancelled():
        return out^
    var all_edits = _compute_line_hunk_edits(src, line_index, res[1])
    for i in range(len(all_edits)):
        if _fmt_edit_within_range(all_edits[i].range, rng):
            out.append(all_edits[i].copy())
    return out^


# ---------------------------------------------------------------------------
# 5. Pure In-Process `onTypeFormatting` (`< 0.5 ms`, Triggers `"\n"`, `":"`)
# ---------------------------------------------------------------------------


def _ot_match_str_prefix(
    bs: ImmSpan[UInt8, _], pos: Int, n: Int
) -> Tuple[Bool, Int, Bool]:
    if pos >= n:
        return (False, 0, False)
    var b = bs[pos]
    if _fmt_is_quote(b):
        return (True, 0, False)
    if pos > 0 and _fmt_is_ident_char(bs[pos - 1]):
        return (False, 0, False)
    var l0 = _fmt_ascii_lower(b)
    var is_p0 = (
        l0 == UInt8(ord("r"))
        or l0 == UInt8(ord("b"))
        or l0 == UInt8(ord("f"))
        or l0 == UInt8(ord("t"))
    )
    if is_p0 and pos + 1 < n and _fmt_is_quote(bs[pos + 1]):
        return (True, 1, l0 == UInt8(ord("r")))
    if is_p0 and pos + 2 < n and _fmt_is_quote(bs[pos + 2]):
        var l1 = _fmt_ascii_lower(bs[pos + 1])
        var r0 = l0 == UInt8(ord("r"))
        var r1 = l1 == UInt8(ord("r"))
        var o0 = (
            l0 == UInt8(ord("t"))
            or l0 == UInt8(ord("f"))
            or l0 == UInt8(ord("b"))
        )
        var o1 = (
            l1 == UInt8(ord("t"))
            or l1 == UInt8(ord("f"))
            or l1 == UInt8(ord("b"))
        )
        if (r0 and o1) or (o0 and r1):
            return (True, 2, True)
    return (False, 0, False)


def _ot_skip_string(
    bs: ImmSpan[UInt8, _], quote_pos: Int, n: Int, is_raw: Bool
) -> Int:
    if quote_pos >= n:
        return n
    var q = bs[quote_pos]
    var is_triple = (
        quote_pos + 2 < n and bs[quote_pos + 1] == q and bs[quote_pos + 2] == q
    )
    var i = quote_pos + (3 if is_triple else 1)
    while i < n:
        var c = bs[i]
        if c == UInt8(ord("\\")):
            if is_raw:
                if i + 1 < n and (
                    bs[i + 1] == q or bs[i + 1] == UInt8(ord("\\"))
                ):
                    i += 2
                else:
                    i += 1
            else:
                i += 2 if i + 1 < n else 1
            continue
        if is_triple:
            if c == q and i + 2 < n and bs[i + 1] == q and bs[i + 2] == q:
                return i + 3
            i += 1
        else:
            if c == q:
                return i + 1
            if _fmt_is_eol(c):
                return i
            i += 1
    return n


def _ot_line_code_end_and_delim_delta(
    bs: ImmSpan[UInt8, _], ls: Int, le: Int
) -> Tuple[Int, Int]:
    """Return `(trimmed_code_end_excluding_comment, net_open_delim_delta)` for line `[ls, le)`.
    """
    var i = ls
    var code_end = ls
    var delta = 0
    while i < le:
        var b = bs[i]
        if b == UInt8(ord("#")):
            break
        var sp = _ot_match_str_prefix(bs, i, le)
        if sp[0]:
            var se = _ot_skip_string(bs, i + sp[1], le, sp[2])
            i = se
            code_end = se
            continue
        if b == UInt8(ord("(")) or b == UInt8(ord("[")) or b == UInt8(ord("{")):
            delta += 1
        elif (
            b == UInt8(ord(")")) or b == UInt8(ord("]")) or b == UInt8(ord("}"))
        ):
            delta -= 1
        if not _fmt_is_hws(b):
            code_end = i + 1
        i += 1
    return (code_end, delta)


def _ot_leading_keyword(
    src: String, bs: ImmSpan[UInt8, _], body_s: Int, body_e: Int
) -> String:
    if body_s >= body_e or not _fmt_is_ident_start(bs[body_s]):
        return String("")
    var p = body_s + 1
    while p < body_e and _fmt_is_ident_char(bs[p]):
        p += 1
    return String(src[byte=body_s:p])


def _ot_line_bounds_before(
    bs: ImmSpan[UInt8, _], cur_ls: Int
) -> Tuple[Int, Int]:
    """Return `(prev_ls, prev_content_end)` for the line immediately preceding `cur_ls`.
    """
    if cur_ls <= 0:
        return (-1, -1)
    var pe = cur_ls - 1
    if pe > 0 and bs[pe] == UInt8(ord("\n")) and bs[pe - 1] == UInt8(ord("\r")):
        pe -= 1
    var ps = pe
    while ps > 0 and not _fmt_is_eol(bs[ps - 1]):
        ps -= 1
    return (ps, pe)


@fieldwise_init
struct _OtCstFrame(Copyable, Movable, TrivialRegisterPassable):
    """Ancestor stack frame for backward CST traversal in on-type formatting."""

    var node: GreenHandle
    var next_idx: Int
    var next_end: Int


struct _OtCstRevCursor(Copyable, Movable):
    """Single-pass backward CST cursor yielding line token summaries in O(depth + visited)."""

    var frames: List[_OtCstFrame]
    var cur_tok: GreenHandle
    var cur_tok_off: Int
    var cur_tok_end: Int
    var has_tok: Bool

    def __init__(out self):
        self.frames = List[_OtCstFrame]()
        self.cur_tok = GreenHandle.INVALID
        self.cur_tok_off = 0
        self.cur_tok_end = 0
        self.has_tok = False

    def seek_before(
        mut self, arena: GreenArena, root: GreenHandle, target_byte: Int
    ):
        """Position cursor immediately before `target_byte` in a single downward descent."""
        self.frames.clear()
        self.has_tok = False
        self.cur_tok = GreenHandle.INVALID
        self.cur_tok_off = 0
        self.cur_tok_end = 0
        if target_byte <= 0 or not root.is_valid():
            return
        var total_len = Int(arena.child_text_len(root))
        if total_len <= 0:
            return
        if not root.is_node():
            self.cur_tok = root
            self.cur_tok_off = 0
            self.cur_tok_end = total_len
            self.has_tok = True
            return
        self.frames.reserve(32)
        if target_byte >= total_len:
            self.frames.append(
                _OtCstFrame(root, arena.node_child_count(root), total_len)
            )
            return
        var pos = target_byte - 1
        var cur = root
        var off = 0
        while cur.is_node():
            var clen = arena.node_child_count(cur)
            var descended = False
            var ch_off = off
            for i in range(clen):
                var ch = arena.node_child_at(cur, i)
                var ch_len = Int(arena.child_text_len(ch))
                var ch_end = ch_off + ch_len
                if pos < ch_end:
                    self.frames.append(_OtCstFrame(cur, i, ch_off))
                    if ch.is_token():
                        self.cur_tok = ch
                        self.cur_tok_off = ch_off
                        self.cur_tok_end = ch_end
                        self.has_tok = True
                        return
                    cur = ch
                    off = ch_off
                    descended = True
                    break
                ch_off = ch_end
            if not descended:
                return

    def line_info(
        mut self, arena: GreenArena, ls: Int, le: Int
    ) -> Tuple[Bool, Int, Int, SyntaxKind, SyntaxKind]:
        """Return `(ok, code_end, delim_delta, first_kind, last_kind)` for strictly decreasing `[ls, le)`."""
        if ls >= le:
            return (True, ls, 0, SyntaxKind.TOK_EOF, SyntaxKind.TOK_EOF)
        var first_k = SyntaxKind.TOK_EOF
        var last_k = SyntaxKind.TOK_EOF
        var last_end = ls
        var delim_delta = 0
        var seen_code = False

        while True:
            if self.has_tok:
                if self.cur_tok_end <= ls:
                    break
                if self.cur_tok_off >= le:
                    self.has_tok = False
                else:
                    var tk = arena.child_kind(self.cur_tok)
                    if tk == SyntaxKind.TOK_SKIPPED_BODY:
                        return (
                            False,
                            ls,
                            0,
                            SyntaxKind.TOK_EOF,
                            SyntaxKind.TOK_EOF,
                        )
                    if not tk.is_trivia():
                        if tk == SyntaxKind.TOK_TRIPLE_STRING and (
                            self.cur_tok_off < ls or self.cur_tok_end > le
                        ):
                            return (
                                False,
                                ls,
                                0,
                                SyntaxKind.TOK_EOF,
                                SyntaxKind.TOK_EOF,
                            )
                        if not seen_code:
                            last_k = tk
                            last_end = (
                                self.cur_tok_end
                                if self.cur_tok_end <= le
                                else le
                            )
                            seen_code = True
                        first_k = tk
                        if tk.is_open_delim():
                            delim_delta += 1
                        elif tk.is_close_delim():
                            delim_delta -= 1
                    if self.cur_tok_off <= ls:
                        break
                    self.has_tok = False

            # Pull previous token, skipping subtrees starting at/after `le` in O(1).
            var found_next = False
            while len(self.frames) > 0:
                var top_idx = len(self.frames) - 1
                var nidx = self.frames[top_idx].next_idx
                if nidx <= 0:
                    _ = self.frames.pop()
                    continue
                var idx = nidx - 1
                var ch_end = self.frames[top_idx].next_end
                if ch_end <= ls:
                    return (True, last_end, delim_delta, first_k, last_k)
                var ch = arena.node_child_at(self.frames[top_idx].node, idx)
                var ch_len = Int(arena.child_text_len(ch))
                var ch_off = ch_end - ch_len
                self.frames[top_idx].next_idx = idx
                self.frames[top_idx].next_end = ch_off
                if ch_off >= le:
                    continue
                if ch.is_token():
                    self.cur_tok = ch
                    self.cur_tok_off = ch_off
                    self.cur_tok_end = ch_end
                    self.has_tok = True
                    found_next = True
                    break
                var cclen = arena.node_child_count(ch)
                self.frames.append(_OtCstFrame(ch, cclen, ch_end))
            if not found_next:
                break

        return (True, last_end, delim_delta, first_k, last_k)


def _ot_line_has_code_info_cursor(
    bs: ImmSpan[UInt8, _],
    body_s: Int,
    body_e: Int,
    tree_opt: Optional[GreenTree],
    use_cst: Bool,
    mut cst_cursor: _OtCstRevCursor,
) -> Tuple[Bool, Int, Int, SyntaxKind, SyntaxKind]:
    """Query CST line token summary via backward cursor when valid; fall back to byte scan."""
    if use_cst:
        if case .some(ref tr) = tree_opt:
            var cinfo = cst_cursor.line_info(tr.arena[], body_s, body_e)
            if cinfo[0]:
                return cinfo
    var linfo = _ot_line_code_end_and_delim_delta(bs, body_s, body_e)
    var code_end = linfo[0]
    var delta = linfo[1]
    if code_end <= body_s:
        return (True, body_s, 0, SyntaxKind.TOK_EOF, SyntaxKind.TOK_EOF)
    var last_k = (
        SyntaxKind.COLON
        if bs[code_end - 1] == UInt8(ord(":"))
        else SyntaxKind.TOK_IDENT
    )
    return (True, code_end, delta, SyntaxKind.TOK_EOF, last_k)


def compute_on_type_formatting(
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    ch: String,
    opts: LspFormattingOptions,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
    tree_opt: Optional[GreenTree] = None,
) -> List[LspTextEdit]:
    """Fast pure in-process auto-indent/dedent on `"\\n"` and `":"` (`< 0.5 ms`, never spawns subprocess).
    """
    var out = List[LspTextEdit]()
    if ch != "\n" and ch != ":":
        return out^
    var bs = src.as_bytes()
    var n = len(bs)
    if n == 0:
        return out^
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    var byte_off = Int(off_opt.value()) if off_opt else Int(
        line_index.byte_offset_from_utf16(src, pos)
    )
    if byte_off < 0:
        byte_off = 0
    if byte_off > n:
        byte_off = n

    var cur_ls = byte_off
    while cur_ls > 0 and not _fmt_is_eol(bs[cur_ls - 1]):
        cur_ls -= 1
    var cur_le = byte_off
    while cur_le < n and not _fmt_is_eol(bs[cur_le]):
        cur_le += 1

    var ml_local = ml_spans_opt.value() if ml_spans_opt else FrozenArc[
        MlSpansIndex
    ](build_ml_spans_index(bs, min(n, cur_le + 3)))
    ref ml_spans = ml_local.get().spans
    ref ml_closed = ml_local.get().closed
    if _fmt_is_line_inside_ml_string_closed(ml_spans, ml_closed, cur_ls):
        return out^

    var use_cst = False
    if case .some(ref tr) = tree_opt:
        if (
            tr.root.is_valid()
            and tr.root.is_node()
            and Int(tr.arena[].child_text_len(tr.root)) == n
        ):
            use_cst = True
            if ch == "\n" and cur_ls < n:
                var cur_tok = token_at_offset(
                    tr.arena[], tr.root, UInt32(cur_ls)
                )
                if (
                    cur_tok.is_valid()
                    and cur_tok.kind(tr.arena[]) == SyntaxKind.TOK_TRIPLE_STRING
                    and Int(cur_tok.byte_offset) < cur_ls
                ):
                    return out^
            elif ch == ":" and byte_off > 0:
                var prev_tok = token_at_offset(
                    tr.arena[], tr.root, UInt32(byte_off - 1)
                )
                if prev_tok.is_valid():
                    var ptk = prev_tok.kind(tr.arena[])
                    if (
                        ptk == SyntaxKind.TOK_COMMENT
                        or ptk.is_string_literal()
                    ):
                        return out^

    var ts = opts.tab_size if opts.tab_size > 0 else 4
    var cur_ws = _fmt_visual_indent(bs, cur_ls, cur_le, ts)
    var cur_cols = cur_ws[0]
    var cur_ws_end = cur_ws[1]
    var cur_lead = String(src[byte=cur_ls:cur_ws_end])

    var cst_cursor = _OtCstRevCursor()
    if use_cst:
        if case .some(ref tr) = tree_opt:
            cst_cursor.seek_before(
                tr.arena[], tr.root, cur_ls if ch == "\n" else cur_le
            )

    if ch == "\n":
        var prev_ls = cur_ls
        var found_prev = False
        var prev_cols = 0
        var prev_ends_colon = False
        var prev_open_delta = 0
        while prev_ls > 0:
            var pb = _ot_line_bounds_before(bs, prev_ls)
            if pb[0] < 0:
                break
            prev_ls = pb[0]
            var prev_le = pb[1]
            if _fmt_is_line_inside_ml_string_closed(
                ml_spans, ml_closed, prev_ls
            ):
                continue
            var pws = _fmt_visual_indent(bs, prev_ls, prev_le, ts)
            if pws[1] >= prev_le or bs[pws[1]] == UInt8(ord("#")):
                continue
            var pinfo = _ot_line_has_code_info_cursor(
                bs, pws[1], prev_le, tree_opt, use_cst, cst_cursor
            )
            if pinfo[1] <= pws[1]:
                continue
            found_prev = True
            prev_cols = pws[0]
            prev_open_delta = pinfo[2]
            prev_ends_colon = pinfo[4] == SyntaxKind.COLON
            break
        if not found_prev:
            return out^

        var target_cols = prev_cols
        if prev_ends_colon or prev_open_delta > 0:
            target_cols = prev_cols + ts
        var desired = _fmt_make_indent_cols(target_cols, opts)
        if desired != cur_lead:
            var rng = line_index.utf16_range(
                src, UInt32(cur_ls), UInt32(cur_ws_end)
            )
            out.append(LspTextEdit(rng, desired^))
        return out^

    # `ch == ":"`: dedent `elif`, `else`, `except`, `finally`, `case` to match enclosing header.
    var cur_info = _ot_line_has_code_info_cursor(
        bs, cur_ws_end, cur_le, tree_opt, use_cst, cst_cursor
    )
    if cur_info[1] <= cur_ws_end or byte_off > cur_info[1]:
        return out^
    var kw_kind = cur_info[3]
    if kw_kind == SyntaxKind.TOK_EOF:
        var kw = _ot_leading_keyword(src, bs, cur_ws_end, cur_info[1])
        kw_kind = lookup_keyword(kw.as_bytes(), 0, kw.byte_length())
    var is_elif_else = (
        kw_kind == SyntaxKind.KW_ELIF or kw_kind == SyntaxKind.KW_ELSE
    )
    var is_except_finally = (
        kw_kind == SyntaxKind.KW_EXCEPT or kw_kind == SyntaxKind.KW_FINALLY
    )
    var is_case = kw_kind == SyntaxKind.KW_CASE
    if not (is_elif_else or is_except_finally or is_case):
        return out^

    var scan_ls = cur_ls
    var target_cols = -1
    var steps = 0
    while scan_ls > 0 and steps < 512:
        steps += 1
        var pb = _ot_line_bounds_before(bs, scan_ls)
        if pb[0] < 0:
            break
        scan_ls = pb[0]
        var sle = pb[1]
        if _fmt_is_line_inside_ml_string_closed(ml_spans, ml_closed, scan_ls):
            continue
        var sws = _fmt_visual_indent(bs, scan_ls, sle, ts)
        var scols = sws[0]
        if scols >= cur_cols:
            continue
        if sws[1] >= sle or bs[sws[1]] == UInt8(ord("#")):
            continue
        var sinfo = _ot_line_has_code_info_cursor(
            bs, sws[1], sle, tree_opt, use_cst, cst_cursor
        )
        if sinfo[1] <= sws[1]:
            continue
        var sk = sinfo[3]
        if sk == SyntaxKind.TOK_EOF:
            var skw = _ot_leading_keyword(src, bs, sws[1], sinfo[1])
            sk = lookup_keyword(skw.as_bytes(), 0, skw.byte_length())
        if is_elif_else:
            if (
                sk == SyntaxKind.KW_IF
                or sk == SyntaxKind.KW_ELIF
                or (
                    kw_kind == SyntaxKind.KW_ELSE
                    and (
                        sk == SyntaxKind.KW_FOR
                        or sk == SyntaxKind.KW_WHILE
                        or sk == SyntaxKind.KW_TRY
                        or sk == SyntaxKind.KW_EXCEPT
                    )
                )
            ):
                target_cols = scols
                break
        elif is_except_finally:
            if sk == SyntaxKind.KW_TRY or sk == SyntaxKind.KW_EXCEPT:
                target_cols = scols
                break
        elif is_case:
            if sk == SyntaxKind.KW_CASE:
                target_cols = scols
                break
            if sk == SyntaxKind.KW_MATCH:
                target_cols = scols + ts
                break

    if target_cols < 0 or target_cols == cur_cols:
        return out^
    var desired = _fmt_make_indent_cols(target_cols, opts)
    var rng = line_index.utf16_range(src, UInt32(cur_ls), UInt32(cur_ws_end))
    out.append(LspTextEdit(rng, desired^))
    return out^


# ---------------------------------------------------------------------------
# 6. Pure In-Process CST-Backed `linkedEditingRange` (`< 0.5 ms`)
# ---------------------------------------------------------------------------


@always_inline
def _le_span_eq_bytes(
    lhs: ImmSpan[UInt8, _], rhs: ImmSpan[UInt8, _]
) -> Bool:
    var n = len(lhs)
    if n != len(rhs):
        return False
    for i in range(n):
        if lhs[i] != rhs[i]:
            return False
    return True


@always_inline
def _le_span_eq_self(span: ImmSpan[UInt8, _]) -> Bool:
    return (
        len(span) == 4
        and span[0] == UInt8(ord("s"))
        and span[1] == UInt8(ord("e"))
        and span[2] == UInt8(ord("l"))
        and span[3] == UInt8(ord("f"))
    )


def _le_cst_find_path(
    arena: GreenArena, root: GreenHandle, target_byte: UInt32
) -> List[RedNode]:
    """Descend from `root` to the leaf token covering `target_byte`, recording ancestors."""
    var path = List[RedNode]()
    if not root.is_valid():
        return path^
    var total_len = arena.child_text_len(root)
    if total_len == 0 or target_byte >= total_len:
        return path^
    var cur = RedNode.root(root)
    path.append(cur)
    while cur.is_node():
        var clen = arena.node_child_count(cur.green)
        var off = cur.byte_offset
        var descended = False
        for i in range(clen):
            var ch = arena.node_child_at(cur.green, i)
            var tlen = arena.child_text_len(ch)
            var ch_end = off + tlen
            if target_byte < ch_end:
                cur = RedNode(ch, off, 0, 0, Int32(i))
                path.append(cur)
                descended = True
                break
            off = ch_end
        if not descended:
            return List[RedNode]()
    return path^


def _le_cst_take_prev_non_trivia(
    arena: GreenArena,
    node: GreenHandle,
    mut prev1_k: SyntaxKind,
    mut prev2_k: SyntaxKind,
    mut prev2_is_self: Bool,
    mut prev3_k: SyntaxKind,
    mut found: Int,
):
    """Walk `node` right-to-left collecting up to 3 non-trivia leaf tokens."""
    if found >= 3:
        return
    if node.is_token():
        var k = arena.child_kind(node)
        if k.is_trivia():
            return
        if found == 0:
            prev1_k = k
        elif found == 1:
            prev2_k = k
            prev2_is_self = (
                k == SyntaxKind.TOK_IDENT
                and _le_span_eq_self(arena.token_bytes_span(node))
            )
        elif found == 2:
            prev3_k = k
        found += 1
        return
    var clen = arena.node_child_count(node)
    for idx in range(clen):
        var ch = arena.node_child_at(node, clen - 1 - idx)
        _le_cst_take_prev_non_trivia(
            arena, ch, prev1_k, prev2_k, prev2_is_self, prev3_k, found
        )
        if found >= 3:
            return


def _le_cst_is_qual_boundary(k: SyntaxKind) -> Bool:
    return (
        k == SyntaxKind.MODULE
        or k == SyntaxKind.BLOCK
        or k == SyntaxKind.HEADER
        or k == SyntaxKind.STMT_LINE
        or k.is_decl_node()
        or k == SyntaxKind.COMPOUND_STMT
    )


def _le_cst_qualifier_before(
    arena: GreenArena, path: List[RedNode]
) -> Tuple[Bool, Bool]:
    """Return `(is_dot_preceded, is_self_dot_preceded)` for the leaf at `path[-1]`."""
    var prev1_k = SyntaxKind.TOK_EOF
    var prev2_k = SyntaxKind.TOK_EOF
    var prev2_is_self = False
    var prev3_k = SyntaxKind.TOK_EOF
    var found = 0

    var idx = len(path) - 1
    while idx > 0 and found < 3:
        var child = path[idx]
        var parent = path[idx - 1]
        var sib_i = Int(child.child_idx) - 1
        while sib_i >= 0 and found < 3:
            var sib = arena.node_child_at(parent.green, sib_i)
            _le_cst_take_prev_non_trivia(
                arena, sib, prev1_k, prev2_k, prev2_is_self, prev3_k, found
            )
            sib_i -= 1
        if found >= 3 or _le_cst_is_qual_boundary(parent.kind(arena)):
            break
        idx -= 1

    var is_dot = prev1_k == SyntaxKind.DOT and prev2_k != SyntaxKind.DOT
    var is_self_dot = (
        prev1_k == SyntaxKind.DOT
        and prev2_is_self
        and prev3_k != SyntaxKind.DOT
    )
    return (is_dot, is_self_dot)


def _le_cst_find_child(
    arena: GreenArena, parent: GreenHandle, parent_off: Int, target: SyntaxKind
) -> Tuple[GreenHandle, Int]:
    var clen = arena.node_child_count(parent)
    var off = parent_off
    for i in range(clen):
        var ch = arena.node_child_at(parent, i)
        if arena.child_kind(ch) == target:
            return (ch, off)
        off += Int(arena.child_text_len(ch))
    return (GreenHandle.INVALID, -1)


def _le_cst_var_decl_name_tok(
    arena: GreenArena, decl_var: GreenHandle, decl_off: Int
) -> Tuple[GreenHandle, Int]:
    """Return `(name_token_handle, abs_byte_offset)` for a `DECL_VAR` node."""
    var hdr_info = _le_cst_find_child(
        arena, decl_var, decl_off, SyntaxKind.HEADER
    )
    var hdr = hdr_info[0]
    if not hdr.is_valid():
        return (GreenHandle.INVALID, -1)
    var clen = arena.node_child_count(hdr)
    var off = hdr_info[1]
    var seen_var_kw = False
    for i in range(clen):
        var ch = arena.node_child_at(hdr, i)
        var tlen = Int(arena.child_text_len(ch))
        if ch.is_token():
            var k = arena.child_kind(ch)
            if not k.is_trivia():
                if not seen_var_kw:
                    if k == SyntaxKind.KW_VAR:
                        seen_var_kw = True
                else:
                    if k == SyntaxKind.TOK_IDENT:
                        return (ch, off)
                    return (GreenHandle.INVALID, -1)
        off += tlen
    return (GreenHandle.INVALID, -1)


struct _LeSelfScanState(Copyable, Movable):
    var prev1_k: SyntaxKind
    var prev1_is_self: Bool
    var prev2_k: SyntaxKind
    var prev2_is_self: Bool
    var prev3_k: SyntaxKind
    var aborted: Bool

    def __init__(out self):
        self.prev1_k = SyntaxKind.TOK_EOF
        self.prev1_is_self = False
        self.prev2_k = SyntaxKind.TOK_EOF
        self.prev2_is_self = False
        self.prev3_k = SyntaxKind.TOK_EOF
        self.aborted = False

    def reset_stmt(mut self):
        self.prev1_k = SyntaxKind.TOK_EOF
        self.prev1_is_self = False
        self.prev2_k = SyntaxKind.TOK_EOF
        self.prev2_is_self = False
        self.prev3_k = SyntaxKind.TOK_EOF


def _le_cst_scan_self_attr(
    src: String,
    line_index: FileLineIndex,
    arena: GreenArena,
    node: GreenHandle,
    node_off: Int,
    target: ImmSpan[UInt8, _],
    mut st: _LeSelfScanState,
    mut ranges: List[LspRange],
):
    if st.aborted:
        return
    if node.is_token():
        var k = arena.child_kind(node)
        if k == SyntaxKind.TOK_SKIPPED_BODY:
            st.aborted = True
            return
        if k.is_trivia():
            return
        var is_self = False
        if k == SyntaxKind.TOK_IDENT:
            var tbs = arena.token_bytes_span(node)
            if (
                st.prev1_k == SyntaxKind.DOT
                and st.prev2_is_self
                and st.prev3_k != SyntaxKind.DOT
                and _le_span_eq_bytes(tbs, target)
            ):
                var tlen = Int(arena.child_text_len(node))
                ranges.append(
                    line_index.utf16_range(
                        src, UInt32(node_off), UInt32(node_off + tlen)
                    )
                )
            is_self = _le_span_eq_self(tbs)
        st.prev3_k = st.prev2_k
        st.prev2_k = st.prev1_k
        st.prev2_is_self = st.prev1_is_self
        st.prev1_k = k
        st.prev1_is_self = is_self
        return

    var nk = arena.child_kind(node)
    if nk.is_type_decl_node():
        return
    var is_boundary = nk == SyntaxKind.STMT_LINE or nk == SyntaxKind.BLOCK
    if is_boundary:
        st.reset_stmt()
    var clen = arena.node_child_count(node)
    var off = node_off
    for i in range(clen):
        var ch = arena.node_child_at(node, i)
        _le_cst_scan_self_attr(src, line_index, arena, ch, off, target, st, ranges)
        if st.aborted:
            return
        off += Int(arena.child_text_len(ch))
    if is_boundary:
        st.reset_stmt()


def _le_cst_scan_fn_header_inline_self(
    src: String,
    line_index: FileLineIndex,
    arena: GreenArena,
    hdr: GreenHandle,
    hdr_off: Int,
    target: ImmSpan[UInt8, _],
    mut st: _LeSelfScanState,
    mut ranges: List[LspRange],
):
    var clen = arena.node_child_count(hdr)
    var off = hdr_off
    var seen_top_colon = False
    var pd = 0
    var bd = 0
    var cd = 0
    for i in range(clen):
        var ch = arena.node_child_at(hdr, i)
        var tlen = Int(arena.child_text_len(ch))
        if seen_top_colon:
            _le_cst_scan_self_attr(
                src, line_index, arena, ch, off, target, st, ranges
            )
            if st.aborted:
                return
        elif ch.is_token():
            var tk = arena.child_kind(ch)
            if tk == SyntaxKind.L_PAREN:
                pd += 1
            elif tk == SyntaxKind.R_PAREN and pd > 0:
                pd -= 1
            elif tk == SyntaxKind.L_BRACKET:
                bd += 1
            elif tk == SyntaxKind.R_BRACKET and bd > 0:
                bd -= 1
            elif tk == SyntaxKind.L_BRACE:
                cd += 1
            elif tk == SyntaxKind.R_BRACE and cd > 0:
                cd -= 1
            elif (
                tk == SyntaxKind.COLON and pd == 0 and bd == 0 and cd == 0
            ):
                seen_top_colon = True
                st.reset_stmt()
        off += tlen


def _le_cst_collect_field_occurrences(
    src: String,
    line_index: FileLineIndex,
    arena: GreenArena,
    scope_blk: GreenHandle,
    blk_off: Int,
    target: ImmSpan[UInt8, _],
    mut st: _LeSelfScanState,
    mut ranges: List[LspRange],
):
    if not scope_blk.is_valid() or st.aborted:
        return
    var clen = arena.node_child_count(scope_blk)
    var off = blk_off
    for i in range(clen):
        var ch = arena.node_child_at(scope_blk, i)
        var tlen = Int(arena.child_text_len(ch))
        if ch.is_node():
            var ck = arena.child_kind(ch)
            if ck == SyntaxKind.DECL_VAR:
                var name_info = _le_cst_var_decl_name_tok(arena, ch, off)
                if name_info[0].is_valid():
                    var ntok = name_info[0]
                    if _le_span_eq_bytes(arena.token_bytes_span(ntok), target):
                        var ntlen = Int(arena.child_text_len(ntok))
                        ranges.append(
                            line_index.utf16_range(
                                src,
                                UInt32(name_info[1]),
                                UInt32(name_info[1] + ntlen),
                            )
                        )
            elif ck == SyntaxKind.DECL_FUNC:
                var h_info = _le_cst_find_child(
                    arena, ch, off, SyntaxKind.HEADER
                )
                if h_info[0].is_valid():
                    _le_cst_scan_fn_header_inline_self(
                        src,
                        line_index,
                        arena,
                        h_info[0],
                        h_info[1],
                        target,
                        st,
                        ranges,
                    )
                var b_info = _le_cst_find_child(
                    arena, ch, off, SyntaxKind.BLOCK
                )
                if b_info[0].is_valid() and not st.aborted:
                    _le_cst_scan_self_attr(
                        src,
                        line_index,
                        arena,
                        b_info[0],
                        b_info[1],
                        target,
                        st,
                        ranges,
                    )
            elif ck == SyntaxKind.COMPOUND_STMT:
                var cb_info = _le_cst_find_child(
                    arena, ch, off, SyntaxKind.BLOCK
                )
                if cb_info[0].is_valid():
                    _le_cst_collect_field_occurrences(
                        src,
                        line_index,
                        arena,
                        cb_info[0],
                        cb_info[1],
                        target,
                        st,
                        ranges,
                    )
            if st.aborted:
                return
        elif arena.child_kind(ch) == SyntaxKind.TOK_SKIPPED_BODY:
            st.aborted = True
            return
        off += tlen


struct _LeFnScanState(Copyable, Movable):
    var prev1_k: SyntaxKind
    var prev2_k: SyntaxKind
    var call_paren_depth: Int
    var cand_active: Bool
    var cand_in_call: Bool
    var cand_is_decl_kw: Bool
    var cand_range_idx: Int
    var has_binding: Bool
    var aborted: Bool

    def __init__(out self):
        self.prev1_k = SyntaxKind.TOK_EOF
        self.prev2_k = SyntaxKind.TOK_EOF
        self.call_paren_depth = 0
        self.cand_active = False
        self.cand_in_call = False
        self.cand_is_decl_kw = False
        self.cand_range_idx = -1
        self.has_binding = False
        self.aborted = False

    def flush_pending(mut self):
        if self.cand_active:
            if self.cand_is_decl_kw:
                self.has_binding = True
            self.cand_active = False
            self.cand_range_idx = -1

    def resolve_pending(mut self, next_k: SyntaxKind, mut ranges: List[LspRange]):
        if not self.cand_active:
            return
        if next_k == SyntaxKind.EQUAL:
            if self.cand_in_call:
                if (
                    self.cand_range_idx >= 0
                    and self.cand_range_idx == len(ranges) - 1
                ):
                    _ = ranges.pop()
            else:
                self.has_binding = True
        elif next_k == SyntaxKind.COLON_EQ or self.cand_is_decl_kw:
            self.has_binding = True
        self.cand_active = False
        self.cand_range_idx = -1

    def reset_stmt(mut self):
        self.flush_pending()
        self.prev1_k = SyntaxKind.TOK_EOF
        self.prev2_k = SyntaxKind.TOK_EOF


def _le_cst_scan_fn_body(
    src: String,
    line_index: FileLineIndex,
    arena: GreenArena,
    node: GreenHandle,
    node_off: Int,
    target: ImmSpan[UInt8, _],
    mut st: _LeFnScanState,
    mut ranges: List[LspRange],
    in_decorator: Bool = False,
):
    if st.aborted:
        return
    if node.is_token():
        var k = arena.child_kind(node)
        if k == SyntaxKind.TOK_SKIPPED_BODY:
            st.aborted = True
            return
        if k.is_trivia():
            return
        st.resolve_pending(k, ranges)
        if k == SyntaxKind.L_PAREN:
            st.call_paren_depth += 1
        elif k == SyntaxKind.R_PAREN and st.call_paren_depth > 0:
            st.call_paren_depth -= 1

        var dot_preceded = (
            st.prev1_k == SyntaxKind.DOT and st.prev2_k != SyntaxKind.DOT
        )
        var skip_dec_head = in_decorator and st.prev1_k == SyntaxKind.AT
        if (
            k == SyntaxKind.TOK_IDENT
            and not dot_preceded
            and not skip_dec_head
            and _le_span_eq_bytes(arena.token_bytes_span(node), target)
        ):
            var tlen = Int(arena.child_text_len(node))
            st.cand_active = True
            st.cand_in_call = st.call_paren_depth > 0
            st.cand_is_decl_kw = (
                st.prev1_k == SyntaxKind.KW_VAR
                or st.prev1_k == SyntaxKind.KW_FOR
                or st.prev1_k == SyntaxKind.KW_AS
            )
            st.cand_range_idx = len(ranges)
            ranges.append(
                line_index.utf16_range(
                    src, UInt32(node_off), UInt32(node_off + tlen)
                )
            )
        st.prev2_k = st.prev1_k
        st.prev1_k = k
        return

    var nk = arena.child_kind(node)
    if nk == SyntaxKind.DECL_FUNC or nk.is_type_decl_node():
        # Skip nested function/type scopes, visiting only decorators evaluated in outer scope.
        st.flush_pending()
        var nh_info = _le_cst_find_child(
            arena, node, node_off, SyntaxKind.HEADER
        )
        if nh_info[0].is_valid():
            var nh = nh_info[0]
            var nh_off = nh_info[1]
            var nh_len = arena.node_child_count(nh)
            for di in range(nh_len):
                var dch = arena.node_child_at(nh, di)
                if arena.child_kind(dch) == SyntaxKind.DECORATOR:
                    var saved_p1 = st.prev1_k
                    var saved_p2 = st.prev2_k
                    var saved_cd = st.call_paren_depth
                    st.prev1_k = SyntaxKind.TOK_EOF
                    st.prev2_k = SyntaxKind.TOK_EOF
                    st.call_paren_depth = 0
                    _le_cst_scan_fn_body(
                        src,
                        line_index,
                        arena,
                        dch,
                        nh_off,
                        target,
                        st,
                        ranges,
                        in_decorator=True,
                    )
                    st.flush_pending()
                    st.prev1_k = saved_p1
                    st.prev2_k = saved_p2
                    st.call_paren_depth = saved_cd
                    if st.aborted:
                        return
                nh_off += Int(arena.child_text_len(dch))
        st.prev1_k = SyntaxKind.TOK_EOF
        st.prev2_k = SyntaxKind.TOK_EOF
        return

    var is_boundary = nk == SyntaxKind.STMT_LINE or nk == SyntaxKind.BLOCK
    if is_boundary:
        st.reset_stmt()
    var clen = arena.node_child_count(node)
    var off = node_off
    for i in range(clen):
        var ch = arena.node_child_at(node, i)
        _le_cst_scan_fn_body(
            src, line_index, arena, ch, off, target, st, ranges, in_decorator
        )
        if st.aborted:
            return
        off += Int(arena.child_text_len(ch))
    if is_boundary:
        st.reset_stmt()


def _le_cst_scan_param_list(
    src: String,
    line_index: FileLineIndex,
    arena: GreenArena,
    plist: GreenHandle,
    plist_off: Int,
    target: ImmSpan[UInt8, _],
    mut has_binding: Bool,
    mut ranges: List[LspRange],
):
    """Collect parameter name matches inside a `(...)` `PARAM_LIST` (skipping `[...]` lists)."""
    var clen = arena.node_child_count(plist)
    if clen == 0:
        return
    if arena.child_kind(arena.node_child_at(plist, 0)) != SyntaxKind.L_PAREN:
        return
    var off = plist_off
    var paren_d = 0
    var br_d = 0
    var brace_d = 0
    var after_colon = False
    for i in range(clen):
        var ch = arena.node_child_at(plist, i)
        var tlen = Int(arena.child_text_len(ch))
        if ch.is_token():
            var tk = arena.child_kind(ch)
            if tk == SyntaxKind.L_PAREN:
                paren_d += 1
                if paren_d == 1:
                    after_colon = False
            elif tk == SyntaxKind.R_PAREN and paren_d > 0:
                paren_d -= 1
            elif tk == SyntaxKind.L_BRACKET:
                br_d += 1
            elif tk == SyntaxKind.R_BRACKET and br_d > 0:
                br_d -= 1
            elif tk == SyntaxKind.L_BRACE:
                brace_d += 1
            elif tk == SyntaxKind.R_BRACE and brace_d > 0:
                brace_d -= 1
            elif paren_d == 1 and br_d == 0 and brace_d == 0:
                if tk == SyntaxKind.COLON or tk == SyntaxKind.EQUAL:
                    after_colon = True
                elif tk == SyntaxKind.COMMA:
                    after_colon = False
                elif (
                    tk == SyntaxKind.TOK_IDENT
                    and not after_colon
                    and _le_span_eq_bytes(arena.token_bytes_span(ch), target)
                ):
                    has_binding = True
                    ranges.append(
                        line_index.utf16_range(
                            src, UInt32(off), UInt32(off + tlen)
                        )
                    )
        off += tlen


def _le_finalize_ranges(
    ranges: List[LspRange], cursor_rng: LspRange
) -> Optional[LspLinkedEditingRanges]:
    if len(ranges) == 0:
        return None
    for ri in range(len(ranges)):
        if ranges[ri] == cursor_rng:
            return Optional(
                LspLinkedEditingRanges(ranges, String(LINKED_WORD_PATTERN))
            )
    return None


def compute_linked_editing_ranges(
    src: String,
    line_index: FileLineIndex,
    pos: LspPosition,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
) -> Optional[LspLinkedEditingRanges]:
    """CST-backed linked editing ranges for locals, params, and `self.<field>` (`< 0.5 ms`).

    Uses `tree` directly (`token_at_offset`, ancestor `DECL_*` / `HEADER` / `BLOCK` /
    `PARAM_LIST` nodes) because `ItemTree` intentionally skips function bodies and
    carries no absolute byte spans. `item_tree`, `interner`, and `ml_spans_opt` remain
    in the signature for caller compatibility.
    """
    _ = item_tree
    _ = interner
    _ = ml_spans_opt
    var bs = src.as_bytes()
    var n = len(bs)
    if n == 0:
        return None
    if not tree.root.is_valid() or not tree.root.is_node():
        return None
    if Int(tree.arena[].child_text_len(tree.root)) != n:
        return None

    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return None
    var byte_off = Int(off_opt.value())
    if byte_off < 0 or byte_off > n:
        return None

    ref arena = tree.arena[]
    var tok_off = byte_off
    var tok = token_at_offset(arena, tree.root, UInt32(byte_off)) if byte_off < n else RedNode(
        GreenHandle.INVALID, 0, 0, 0, -1
    )
    var use_prev = False
    if tok.is_valid():
        var tk = tok.kind(arena)
        if tk == SyntaxKind.TOK_COMMENT or tk.is_string_literal():
            return None
        if tk == SyntaxKind.TOK_IDENT:
            pass
        elif (
            tk.is_keyword()
            or tk == SyntaxKind.TOK_BACKTICK
            or tk.is_literal()
        ):
            return None
        else:
            use_prev = True
    else:
        use_prev = True

    if use_prev:
        if byte_off <= 0 or _fmt_is_eol(bs[byte_off - 1]):
            return None
        var prev_tok = token_at_offset(arena, tree.root, UInt32(byte_off - 1))
        if (
            not prev_tok.is_valid()
            or prev_tok.kind(arena) != SyntaxKind.TOK_IDENT
            or Int(prev_tok.end(arena)) != byte_off
        ):
            return None
        tok = prev_tok
        tok_off = byte_off - 1

    var name_span = arena.token_bytes_span(tok.green)
    if len(name_span) == 0 or not _fmt_is_ident_start(name_span[0]):
        return None
    if _le_span_eq_self(name_span):
        return None

    var tok_lo = tok.byte_offset
    var tok_hi = tok.end(arena)
    var cursor_rng = line_index.utf16_range(src, tok_lo, tok_hi)

    var path = _le_cst_find_path(arena, tree.root, UInt32(tok_off))
    if len(path) < 2:
        return None
    var qual = _le_cst_qualifier_before(arena, path)
    var is_dot_preceded = qual[0]
    var is_self_dot_preceded = qual[1]

    # Locate innermost enclosing `DECL_FUNC`, `DECL_*` type node, and direct `DECL_VAR`.
    var enc_fn_node = GreenHandle.INVALID
    var enc_fn_off = 0
    var enc_type_node = GreenHandle.INVALID
    var enc_type_off = 0
    var direct_var_node = GreenHandle.INVALID
    var direct_var_off = 0
    var saw_decorator = False
    var stopped_fn = False
    var p_idx = len(path) - 2
    while p_idx >= 0:
        var rn = path[p_idx]
        var rk = rn.kind(arena)
        if rk == SyntaxKind.DECORATOR:
            saw_decorator = True
        elif rk == SyntaxKind.DECL_FUNC:
            if saw_decorator:
                saw_decorator = False
            elif not enc_fn_node.is_valid() and not stopped_fn:
                enc_fn_node = rn.green
                enc_fn_off = Int(rn.byte_offset)
        elif rk.is_type_decl_node():
            if saw_decorator:
                saw_decorator = False
            else:
                stopped_fn = True
                if not enc_type_node.is_valid():
                    enc_type_node = rn.green
                    enc_type_off = Int(rn.byte_offset)
        elif rk == SyntaxKind.DECL_VAR:
            if (
                not enc_fn_node.is_valid()
                and not enc_type_node.is_valid()
                and not direct_var_node.is_valid()
            ):
                direct_var_node = rn.green
                direct_var_off = Int(rn.byte_offset)
        p_idx -= 1

    # Case A: `self.<field>` or direct `var <field>` inside enclosing type declaration.
    var is_self_field = False
    if is_self_dot_preceded and enc_type_node.is_valid():
        is_self_field = True
    elif (
        not is_dot_preceded
        and not enc_fn_node.is_valid()
        and enc_type_node.is_valid()
        and direct_var_node.is_valid()
    ):
        var dvar_name = _le_cst_var_decl_name_tok(
            arena, direct_var_node, direct_var_off
        )
        if dvar_name[0].is_valid() and UInt32(dvar_name[1]) == tok_lo:
            is_self_field = True

    if is_self_field:
        var blk_info = _le_cst_find_child(
            arena, enc_type_node, enc_type_off, SyntaxKind.BLOCK
        )
        if not blk_info[0].is_valid():
            return None
        var ranges = List[LspRange]()
        var st = _LeSelfScanState()
        _le_cst_collect_field_occurrences(
            src,
            line_index,
            arena,
            blk_info[0],
            blk_info[1],
            name_span,
            st,
            ranges,
        )
        if st.aborted:
            return None
        return _le_finalize_ranges(ranges, cursor_rng)

    # Case B: Local variable or parameter inside enclosing `DECL_FUNC`.
    if is_dot_preceded or not enc_fn_node.is_valid():
        return None
    var hdr_info = _le_cst_find_child(
        arena, enc_fn_node, enc_fn_off, SyntaxKind.HEADER
    )
    var blk_info = _le_cst_find_child(
        arena, enc_fn_node, enc_fn_off, SyntaxKind.BLOCK
    )
    var ranges = List[LspRange]()
    var st = _LeFnScanState()
    if hdr_info[0].is_valid():
        var hdr = hdr_info[0]
        var off = hdr_info[1]
        var clen = arena.node_child_count(hdr)
        var seen_top_colon = False
        var pd = 0
        var bd = 0
        var cd = 0
        for i in range(clen):
            var ch = arena.node_child_at(hdr, i)
            var tlen = Int(arena.child_text_len(ch))
            if seen_top_colon:
                _le_cst_scan_fn_body(
                    src, line_index, arena, ch, off, name_span, st, ranges
                )
                if st.aborted:
                    return None
            elif ch.is_node():
                if (
                    arena.child_kind(ch) == SyntaxKind.PARAM_LIST
                    and pd == 0
                    and bd == 0
                    and cd == 0
                ):
                    _le_cst_scan_param_list(
                        src,
                        line_index,
                        arena,
                        ch,
                        off,
                        name_span,
                        st.has_binding,
                        ranges,
                    )
            else:
                var tk = arena.child_kind(ch)
                if tk == SyntaxKind.L_PAREN:
                    pd += 1
                elif tk == SyntaxKind.R_PAREN and pd > 0:
                    pd -= 1
                elif tk == SyntaxKind.L_BRACKET:
                    bd += 1
                elif tk == SyntaxKind.R_BRACKET and bd > 0:
                    bd -= 1
                elif tk == SyntaxKind.L_BRACE:
                    cd += 1
                elif tk == SyntaxKind.R_BRACE and cd > 0:
                    cd -= 1
                elif (
                    tk == SyntaxKind.COLON
                    and pd == 0
                    and bd == 0
                    and cd == 0
                ):
                    seen_top_colon = True
                    st.reset_stmt()
            off += tlen
        st.flush_pending()

    if blk_info[0].is_valid():
        _le_cst_scan_fn_body(
            src,
            line_index,
            arena,
            blk_info[0],
            blk_info[1],
            name_span,
            st,
            ranges,
        )
        if st.aborted:
            return None
        st.flush_pending()

    if not st.has_binding:
        return None
    return _le_finalize_ranges(ranges, cursor_rng)
