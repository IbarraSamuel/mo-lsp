"""Standalone `mo-fmt` CLI driver (`mo_v4.fmt.cli`).

Pure Rank-2 CLI depending only on `std.*` and sibling `mo_v4.fmt` modules.
Supports in-place file/directory formatting, `--check`, `--diff`, `--stdin`,
`-l`/`--line-length`, `--quote-style`, and `--no-magic-trailing-comma`.
"""

from std.collections import List, Optional, Set
from std.ffi import c_int, c_size_t, c_ssize_t, external_call
from std.memory import MutPointer
from std.os import listdir, stat
from std.os.path import (
    dirname,
    exists,
    isdir,
    isfile,
    join,
    normpath,
    realpath,
)
from std.sys import CompilationTarget, argv

from .format_cst import format_source
from .options import FormatOptions

comptime _STDIN_CHUNK_BYTES: Int = 65536
comptime _DIFF_CONTEXT: Int = 3
comptime _DIFF_LOOKAHEAD: Int = 64
comptime _EINTR: Int32 = 4


struct FmtCliConfig(Copyable, Movable):
    """Parsed command-line options for `bin/mo-fmt`."""

    var paths: List[String]
    var check_only: Bool
    var diff_only: Bool
    var use_stdin: Bool
    var show_help: Bool
    var line_length: Int
    var quote_style: String
    var magic_trailing_comma: Bool

    def __init__(out self):
        self.paths = List[String]()
        self.check_only = False
        self.diff_only = False
        self.use_stdin = False
        self.show_help = False
        self.line_length = 80
        self.quote_style = String("double")
        self.magic_trailing_comma = True

    def __init__(out self, *, copy: Self):
        self.paths = copy.paths.copy()
        self.check_only = copy.check_only
        self.diff_only = copy.diff_only
        self.use_stdin = copy.use_stdin
        self.show_help = copy.show_help
        self.line_length = copy.line_length
        self.quote_style = copy.quote_style.copy()
        self.magic_trailing_comma = copy.magic_trailing_comma


struct FmtCliParseResult(Copyable, Movable):
    """Outcome of `parse_fmt_cli_args`."""

    var ok: Bool
    var exit_code: Int
    var error_message: String
    var config: FmtCliConfig

    def __init__(
        out self,
        ok: Bool,
        exit_code: Int,
        error_message: String,
        var config: FmtCliConfig,
    ):
        self.ok = ok
        self.exit_code = exit_code
        self.error_message = error_message.copy()
        self.config = config^


struct FmtCliRunOutput(Copyable, Movable):
    """Captured output and exit code of `run_fmt_cli_with_args`."""

    var exit_code: Int
    var stdout_text: String
    var stderr_text: String

    def __init__(
        out self,
        exit_code: Int,
        var stdout_text: String,
        var stderr_text: String,
    ):
        self.exit_code = exit_code
        self.stdout_text = stdout_text^
        self.stderr_text = stderr_text^


def fmt_usage_text() -> String:
    return String(
        "Usage: mo-fmt [OPTIONS] <paths...>\n"
        "       mo-fmt [OPTIONS] --stdin\n"
        "\n"
        "Native Mojo formatter (`mo_v4.fmt`).\n"
        "\n"
        "Options:\n"
        "  --check                     Do not write files; exit 1 if any file would change\n"
        "  --diff                      Do not write files; print unified diff to stdout\n"
        "  --stdin                     Read source from stdin and write formatted output to stdout\n"
        "  -l, --line-length <N>       Maximum line length (default: 80)\n"
        "  --quote-style <style>       Quote style: double | single | preserve (default: double)\n"
        "  --no-magic-trailing-comma   Disable magic trailing comma preservation\n"
        "  -h, --help                  Show this help message and exit\n"
        "\n"
        "Exit codes:\n"
        "  0  Success (all files formatted or already formatted)\n"
        "  1  --check found unformatted code, or syntax/safety error prevented formatting\n"
        "  2  Invalid CLI usage, missing/unreadable path, or stdin read error\n"
    )


def _parse_positive_int(raw: String) -> Optional[Int]:
    var bs = raw.as_bytes()
    if len(bs) == 0:
        return None
    var acc = 0
    for i in range(len(bs)):
        var b = bs[i]
        if b < UInt8(ord("0")) or b > UInt8(ord("9")):
            return None
        var digit = Int(b - UInt8(ord("0")))
        if acc > (1_000_000 - digit) // 10:
            return None
        acc = acc * 10 + digit
    if acc <= 0:
        return None
    return Optional(acc)


def _is_valid_quote_style(val: String) -> Bool:
    return val == "double" or val == "single" or val == "preserve"


def _make_parse_error(message: String) -> FmtCliParseResult:
    return FmtCliParseResult(
        ok=False,
        exit_code=2,
        error_message=message,
        config=FmtCliConfig(),
    )


def _take_flag_value(
    args: List[String],
    mut idx: Int,
    flag_name: StaticString,
    inline_val: Optional[String],
) -> Tuple[Bool, String, String]:
    if case .some(v) = inline_val:
        if v.byte_length() == 0:
            return (
                False,
                String(""),
                String("error: option '", flag_name, "' requires a value"),
            )
        return (True, v.copy(), String(""))
    if idx + 1 >= len(args):
        return (
            False,
            String(""),
            String("error: option '", flag_name, "' requires a value"),
        )
    idx += 1
    return (True, args[idx].copy(), String(""))


def parse_fmt_cli_args(args: List[String]) -> FmtCliParseResult:
    """Parse CLI arguments for `bin/mo-fmt`."""
    var cfg = FmtCliConfig()
    var after_dd = False
    var i = 0
    while i < len(args):
        var arg = args[i]
        if not after_dd and arg == "--":
            after_dd = True
            i += 1
            continue
        if after_dd or not arg.startswith("-") or arg == "-":
            if not after_dd and arg == "-":
                cfg.use_stdin = True
            else:
                cfg.paths.append(arg.copy())
            i += 1
            continue

        if arg == "-h" or arg == "--help":
            cfg.show_help = True
            return FmtCliParseResult(True, 0, String(""), cfg^)
        if arg == "--check":
            cfg.check_only = True
            i += 1
            continue
        if arg == "--diff":
            cfg.diff_only = True
            i += 1
            continue
        if arg == "--stdin":
            cfg.use_stdin = True
            i += 1
            continue
        if arg == "--no-magic-trailing-comma":
            cfg.magic_trailing_comma = False
            i += 1
            continue

        if (
            arg == "-l"
            or arg == "--line-length"
            or arg.startswith("--line-length=")
            or (arg.startswith("-l") and arg.byte_length() > 2)
        ):
            var inline_v: Optional[String] = None
            if arg.startswith("--line-length="):
                inline_v = Optional(String(arg[byte=14:]))
            elif arg.startswith("-l") and arg != "-l":
                inline_v = Optional(String(arg[byte=2:]))
            var taken = _take_flag_value(args, i, "--line-length", inline_v)
            if not taken[0]:
                return _make_parse_error(taken[2])
            var parsed_len = _parse_positive_int(taken[1])
            if not parsed_len:
                return _make_parse_error(
                    String(
                        "error: invalid --line-length value '",
                        taken[1],
                        "' (expected positive integer)",
                    )
                )
            cfg.line_length = parsed_len.value()
            i += 1
            continue

        if arg == "--quote-style" or arg.startswith("--quote-style="):
            var inline_v: Optional[String] = None
            if arg.startswith("--quote-style="):
                inline_v = Optional(String(arg[byte=14:]))
            var taken = _take_flag_value(args, i, "--quote-style", inline_v)
            if not taken[0]:
                return _make_parse_error(taken[2])
            if not _is_valid_quote_style(taken[1]):
                return _make_parse_error(
                    String(
                        "error: invalid --quote-style value '",
                        taken[1],
                        "' (expected double|single|preserve)",
                    )
                )
            cfg.quote_style = taken[1].copy()
            i += 1
            continue

        return _make_parse_error(String("error: unknown option '", arg, "'"))

    if cfg.use_stdin and len(cfg.paths) > 0:
        return _make_parse_error(
            String("error: --stdin cannot be combined with file or directory paths")
        )
    if not cfg.use_stdin and len(cfg.paths) == 0:
        return _make_parse_error(
            String(
                "error: no input paths specified (use --stdin to read from standard input)"
            )
        )
    return FmtCliParseResult(True, 0, String(""), cfg^)


def _canonicalize_or_norm(path: String) -> String:
    if path.byte_length() == 0:
        return String("")
    if exists(path):
        try:
            return realpath(path)
        except:
            return normpath(path)
    return normpath(path)


def _is_mojo_filename(name: String) -> Bool:
    return name.endswith(".mojo") or name.endswith(".🔥")


def _is_skipped_dir_name(name: String) -> Bool:
    return (
        name == ".pixi"
        or name == ".git"
        or name == "build"
        or name == "__pycache__"
        or name == ".mojo_cache"
    )


def _collect_mojo_files_in_dir(
    dir_path: String,
    mut out_files: List[String],
    mut visited_dirs: Set[String],
    mut seen_files: Set[String],
) raises:
    var canon_dir = _canonicalize_or_norm(dir_path)
    if canon_dir.byte_length() > 0:
        if canon_dir in visited_dirs:
            return
        visited_dirs.add(canon_dir^)
    var entries = listdir(dir_path)
    sort(entries)
    for i in range(len(entries)):
        var name = entries[i]
        var full = join(dir_path, name)
        if isdir(full):
            if _is_skipped_dir_name(name):
                continue
            _collect_mojo_files_in_dir(
                full, out_files, visited_dirs, seen_files
            )
        elif isfile(full) and _is_mojo_filename(name):
            var canon_file = _canonicalize_or_norm(full)
            var dedup_key = canon_file if canon_file.byte_length() > 0 else full
            if dedup_key not in seen_files:
                seen_files.add(dedup_key^)
                out_files.append(full)


def _last_errno() -> Int32:
    comptime if CompilationTarget.is_macos():
        return Int32(
            external_call[
                "__error", MutPointer[c_int, MutUnsafeUntrackedOrigin]
            ]()[]
        )
    else:
        return Int32(
            external_call[
                "__errno_location", MutPointer[c_int, MutUnsafeUntrackedOrigin]
            ]()[]
        )


def _read_all_stdin() -> Tuple[Bool, String, String]:
    var acc = List[UInt8]()
    var chunk = List[UInt8](length=_STDIN_CHUNK_BYTES, fill=UInt8(0))
    while True:
        var n = Int(
            external_call["read", c_ssize_t](
                c_int(0), chunk.unsafe_ptr(), c_size_t(_STDIN_CHUNK_BYTES)
            )
        )
        if n > 0:
            var old_len = len(acc)
            acc.reserve(old_len + n)
            for i in range(n):
                acc.append(chunk[i])
            continue
        if n == 0:
            break
        if _last_errno() == _EINTR:
            continue
        return (False, String(""), String("error: failed to read from stdin\n"))
    try:
        return (True, String(from_utf8=acc), String(""))
    except err:
        return (
            False,
            String(""),
            String("error: invalid UTF-8 on stdin: ", String(err), "\n"),
        )


def _write_exact_fd(fd: c_int, text: String) -> Bool:
    var bs = text.as_bytes()
    var total = len(bs)
    var off = 0
    while off < total:
        var rem = total - off
        var n = Int(
            external_call["write", c_ssize_t](
                fd, bs.unsafe_ptr().unsafe_offset(off), c_size_t(rem)
            )
        )
        if n > 0:
            off += n
            continue
        if n < 0 and _last_errno() == _EINTR:
            continue
        return False
    return True


def _split_diff_lines(text: String) -> List[String]:
    var lines = List[String]()
    var bs = text.as_bytes()
    var n = len(bs)
    var start = 0
    var i = 0
    while i < n:
        var b = bs[i]
        if b == UInt8(ord("\n")):
            lines.append(String(StringSpan(unsafe_from_utf8=bs[start : i + 1])))
            i += 1
            start = i
        elif b == UInt8(ord("\r")):
            if i + 1 < n and bs[i + 1] == UInt8(ord("\n")):
                lines.append(
                    String(StringSpan(unsafe_from_utf8=bs[start : i + 2]))
                )
                i += 2
            else:
                lines.append(
                    String(StringSpan(unsafe_from_utf8=bs[start : i + 1]))
                )
                i += 1
            start = i
        else:
            i += 1
    if start < n:
        lines.append(String(StringSpan(unsafe_from_utf8=bs[start:n])))
    return lines^


def _write_diff_line(mut out: String, prefix: StaticString, line: String):
    out.write(prefix)
    out.write(line)
    var bs = line.as_bytes()
    if len(bs) == 0 or (
        bs[len(bs) - 1] != UInt8(ord("\n"))
        and bs[len(bs) - 1] != UInt8(ord("\r"))
    ):
        out.write("\n\\ No newline at end of file\n")


def _build_unified_diff(
    label: String, orig: String, fmt: String
) -> String:
    """Build standard unified diff between `orig` and `fmt`."""
    if orig == fmt:
        return String("")
    var ol = _split_diff_lines(orig)
    var fl = _split_diff_lines(fmt)
    var on = len(ol)
    var fn_n = len(fl)

    # Collect changed spans `(o_s, o_e, f_s, f_e)`.
    var spans = List[Tuple[Int, Int, Int, Int]]()
    var oi = 0
    var fi = 0
    while oi < on or fi < fn_n:
        if oi < on and fi < fn_n and ol[oi] == fl[fi]:
            oi += 1
            fi += 1
            continue
        var hs_o = oi
        var hs_f = fi
        while oi < on or fi < fn_n:
            if oi < on and fi < fn_n and ol[oi] == fl[fi]:
                break
            var best_d = _DIFF_LOOKAHEAD * 4
            var best_ao = -1
            var best_af = -1
            var o_lim = min(on, oi + _DIFF_LOOKAHEAD)
            var f_lim = min(fn_n, fi + _DIFF_LOOKAHEAD)
            for ao in range(oi, o_lim):
                for af in range(fi, f_lim):
                    var d = (ao - oi) + (af - fi)
                    if d >= best_d or d == 0:
                        continue
                    if ol[ao] == fl[af]:
                        best_d = d
                        best_ao = ao
                        best_af = af
            if best_ao >= 0:
                oi = best_ao
                fi = best_af
                break
            oi = on
            fi = fn_n
        spans.append((hs_o, oi, hs_f, fi))

    if len(spans) == 0:
        return String("")

    var diff_label = label
    if diff_label.startswith("/"):
        diff_label = String(label[byte=1:])
    var out = String("")
    out.write("--- a/")
    out.write(diff_label)
    out.write("\n+++ b/")
    out.write(diff_label)
    out.write("\n")

    # Group adjacent spans whose context overlaps.
    var s_idx = 0
    while s_idx < len(spans):
        var first = spans[s_idx]
        var h_os = max(0, first[0] - _DIFF_CONTEXT)
        var h_fs = max(0, first[2] - _DIFF_CONTEXT)
        var h_oe = min(on, first[1] + _DIFF_CONTEXT)
        var h_fe = min(fn_n, first[3] + _DIFF_CONTEXT)
        var last_idx = s_idx
        while last_idx + 1 < len(spans):
            var nxt = spans[last_idx + 1]
            if nxt[0] - _DIFF_CONTEXT <= h_oe:
                last_idx += 1
                h_oe = min(on, nxt[1] + _DIFF_CONTEXT)
                h_fe = min(fn_n, nxt[3] + _DIFF_CONTEXT)
            else:
                break

        var o_count = h_oe - h_os
        var f_count = h_fe - h_fs
        var o_hdr = h_os + 1 if o_count > 0 else h_os
        var f_hdr = h_fs + 1 if f_count > 0 else h_fs
        out.write("@@ -")
        out.write(o_hdr)
        out.write(",")
        out.write(o_count)
        out.write(" +")
        out.write(f_hdr)
        out.write(",")
        out.write(f_count)
        out.write(" @@\n")

        var cur_o = h_os
        var cur_f = h_fs
        for k in range(s_idx, last_idx + 1):
            var sp = spans[k]
            while cur_o < sp[0] and cur_f < sp[2]:
                _write_diff_line(out, " ", ol[cur_o])
                cur_o += 1
                cur_f += 1
            while cur_o < sp[0]:
                _write_diff_line(out, "-", ol[cur_o])
                cur_o += 1
            while cur_f < sp[2]:
                _write_diff_line(out, "+", fl[cur_f])
                cur_f += 1
            for r in range(sp[0], sp[1]):
                _write_diff_line(out, "-", ol[r])
            for r in range(sp[2], sp[3]):
                _write_diff_line(out, "+", fl[r])
            cur_o = sp[1]
            cur_f = sp[3]
        while cur_o < h_oe and cur_f < h_fe:
            _write_diff_line(out, " ", ol[cur_o])
            cur_o += 1
            cur_f += 1

        s_idx = last_idx + 1

    return out^


def _read_text_file(path: String) -> Tuple[Bool, String, String]:
    try:
        with open(path, "r") as f:
            return (True, f.read(), String(""))
    except err:
        return (
            False,
            String(""),
            String("error: failed to read '", path, "': ", String(err), "\n"),
        )


def _write_text_file(path: String, text: String) -> Optional[String]:
    var target: String
    try:
        target = realpath(path)
    except err:
        return Optional(
            String("error: failed to resolve '", path, "': ", String(err), "\n")
        )

    var mode: c_int
    try:
        var st = stat(target)
        mode = c_int(Int(st.st_mode) & 0o7777)
    except err:
        return Optional(
            String("error: failed to stat '", target, "': ", String(err), "\n")
        )

    var parent = dirname(target)
    var tmpl_str = (
        join(parent, ".mo-fmt.tmp.XXXXXX")
        if parent.byte_length() > 0
        else String(".mo-fmt.tmp.XXXXXX")
    )
    var tmpl_bs = tmpl_str.as_bytes()
    var tmpl = List[UInt8](capacity=len(tmpl_bs) + 1)
    for i in range(len(tmpl_bs)):
        tmpl.append(tmpl_bs[i])
    tmpl.append(UInt8(0))

    var fd = external_call["mkstemp", c_int](tmpl.unsafe_ptr())
    if fd < 0:
        var err_no = _last_errno()
        _ = len(tmpl)
        return Optional(
            String(
                "error: failed to create temp file for '",
                target,
                "' (errno=",
                err_no,
                ")\n",
            )
        )

    if not _write_exact_fd(fd, text):
        var err_no = _last_errno()
        _ = external_call["close", c_int](fd)
        _ = external_call["unlink", c_int](tmpl.unsafe_ptr())
        _ = len(tmpl)
        return Optional(
            String(
                "error: failed to write temp file for '",
                target,
                "' (errno=",
                err_no,
                ")\n",
            )
        )

    while True:
        if external_call["fsync", c_int](fd) == 0:
            break
        var err_no = _last_errno()
        if err_no == _EINTR:
            continue
        _ = external_call["close", c_int](fd)
        _ = external_call["unlink", c_int](tmpl.unsafe_ptr())
        _ = len(tmpl)
        return Optional(
            String(
                "error: failed to fsync temp file for '",
                target,
                "' (errno=",
                err_no,
                ")\n",
            )
        )

    while True:
        if external_call["fchmod", c_int](fd, mode) == 0:
            break
        var err_no = _last_errno()
        if err_no == _EINTR:
            continue
        _ = external_call["close", c_int](fd)
        _ = external_call["unlink", c_int](tmpl.unsafe_ptr())
        _ = len(tmpl)
        return Optional(
            String(
                "error: failed to preserve mode for '",
                target,
                "' (errno=",
                err_no,
                ")\n",
            )
        )

    if external_call["close", c_int](fd) != 0:
        var err_no = _last_errno()
        _ = external_call["unlink", c_int](tmpl.unsafe_ptr())
        _ = len(tmpl)
        return Optional(
            String(
                "error: failed to close temp file for '",
                target,
                "' (errno=",
                err_no,
                ")\n",
            )
        )

    var target_c = target.copy()
    var rename_rc = external_call["rename", c_int](
        tmpl.unsafe_ptr(), target_c.as_c_string_span()
    )
    var rename_err = _last_errno() if rename_rc != 0 else Int32(0)
    _ = target_c.byte_length()
    if rename_rc != 0:
        _ = external_call["unlink", c_int](tmpl.unsafe_ptr())
        _ = len(tmpl)
        return Optional(
            String(
                "error: failed to rename temp file onto '",
                target,
                "' (errno=",
                rename_err,
                ")\n",
            )
        )

    _ = len(tmpl)
    return None


def run_fmt_cli_with_args(
    args: List[String], stdin_override: Optional[String] = None
) -> FmtCliRunOutput:
    """Execute `mo-fmt` CLI logic in-process for testing or entrypoint use."""
    var parsed = parse_fmt_cli_args(args)
    if not parsed.ok:
        return FmtCliRunOutput(
            parsed.exit_code,
            String(""),
            String(parsed.error_message, "\n"),
        )
    ref cfg = parsed.config
    if cfg.show_help:
        return FmtCliRunOutput(0, fmt_usage_text(), String(""))

    var opts = FormatOptions(
        line_length=cfg.line_length,
        tab_size=4,
        insert_spaces=True,
        quote_style=cfg.quote_style,
        magic_trailing_comma=cfg.magic_trailing_comma,
        trim_trailing_whitespace=True,
        insert_final_newline=True,
        trim_final_newlines=True,
        safe_verify=True,
    )

    if cfg.use_stdin:
        var src: String
        if case .some(s) = stdin_override:
            src = s.copy()
        else:
            var sr = _read_all_stdin()
            if not sr[0]:
                return FmtCliRunOutput(2, String(""), sr[2])
            src = sr[1]
        var res = format_source(src, opts)
        if not res.ok:
            return FmtCliRunOutput(
                1, String(""), String("error: <stdin>: ", res.error, "\n")
            )
        if cfg.diff_only:
            var diff = _build_unified_diff(String("<stdin>"), src, res.text)
            var rc = 1 if (cfg.check_only and res.changed) else 0
            return FmtCliRunOutput(rc, diff^, String(""))
        if cfg.check_only:
            var rc = 1 if res.changed else 0
            var err_s = (
                String("would reformat <stdin>\n") if res.changed else String("")
            )
            return FmtCliRunOutput(rc, String(""), err_s^)
        return FmtCliRunOutput(0, res.text.copy(), String(""))

    # Collect target files from explicit file/directory paths.
    var files = List[String]()
    var visited_dirs = Set[String]()
    var seen_files = Set[String]()
    var stdout_buf = String("")
    var stderr_buf = String("")
    var had_io_error = False

    for i in range(len(cfg.paths)):
        var p = cfg.paths[i]
        if not exists(p):
            stderr_buf.write("error: path does not exist: '")
            stderr_buf.write(p)
            stderr_buf.write("'\n")
            had_io_error = True
            continue
        if isdir(p):
            try:
                _collect_mojo_files_in_dir(p, files, visited_dirs, seen_files)
            except err:
                stderr_buf.write("error: failed to scan directory '")
                stderr_buf.write(p)
                stderr_buf.write("': ")
                stderr_buf.write(String(err))
                stderr_buf.write("\n")
                had_io_error = True
        elif isfile(p):
            var canon = _canonicalize_or_norm(p)
            var key = canon if canon.byte_length() > 0 else p
            if key not in seen_files:
                seen_files.add(key^)
                files.append(p.copy())
        else:
            stderr_buf.write("error: path is not a regular file or directory: '")
            stderr_buf.write(p)
            stderr_buf.write("'\n")
            had_io_error = True

    if had_io_error:
        return FmtCliRunOutput(2, stdout_buf^, stderr_buf^)

    var changed_count = 0
    var had_fmt_error = False
    for i in range(len(files)):
        var path = files[i]
        var rr = _read_text_file(path)
        if not rr[0]:
            stderr_buf.write(rr[2])
            had_io_error = True
            continue
        var src = rr[1]
        var res = format_source(src, opts)
        if not res.ok:
            stderr_buf.write("error: ")
            stderr_buf.write(path)
            stderr_buf.write(": ")
            stderr_buf.write(res.error)
            stderr_buf.write("\n")
            had_fmt_error = True
            continue
        if res.changed:
            changed_count += 1
            if cfg.diff_only:
                stdout_buf.write(_build_unified_diff(path, src, res.text))
            elif cfg.check_only:
                stderr_buf.write("would reformat ")
                stderr_buf.write(path)
                stderr_buf.write("\n")
            else:
                if case .some(werr) = _write_text_file(path, res.text):
                    stderr_buf.write(werr)
                    had_io_error = True

    if had_io_error:
        return FmtCliRunOutput(2, stdout_buf^, stderr_buf^)
    if had_fmt_error:
        return FmtCliRunOutput(1, stdout_buf^, stderr_buf^)
    if cfg.check_only and changed_count > 0:
        return FmtCliRunOutput(1, stdout_buf^, stderr_buf^)
    return FmtCliRunOutput(0, stdout_buf^, stderr_buf^)


def run_fmt_cli() -> Int:
    """Parse process argv, write exact stdout/stderr bytes, and return exit code."""
    var raw_args = argv()
    var args = List[String]()
    for i in range(1, len(raw_args)):
        args.append(String(raw_args[i]))
    var out = run_fmt_cli_with_args(args)
    var exit_code = out.exit_code
    if out.stdout_text.byte_length() > 0:
        if not _write_exact_fd(c_int(1), out.stdout_text):
            exit_code = 2
            _ = _write_exact_fd(
                c_int(2), String("error: failed to write to stdout\n")
            )
    if out.stderr_text.byte_length() > 0:
        _ = _write_exact_fd(c_int(2), out.stderr_text)
    return exit_code
