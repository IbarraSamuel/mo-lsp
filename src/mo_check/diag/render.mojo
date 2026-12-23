"""Phase 6 deterministic human and JSON Schema v1 diagnostic renderer (`01` §8.2)."""

from std.collections import List
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.ir.ids import FileSpan
from mo_check.ir.line_index import FileLineIndex


def _hex_nibble(n: Byte) -> String:
    comptime HEX: StaticString = "0123456789abcdef"
    return String(HEX[byte=Int(n)])


def write_json_escaped(mut writer: Some[Writer], text: String):
    """Write text with RFC 8259 JSON string escaping (without outer quotes)."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    var chunk_start = 0

    for i in range(n):
        var b = bytes[i]
        var needs_escape = b == 0x22 or b == 0x5C or b < 0x20
        if not needs_escape:
            continue

        if i > chunk_start:
            writer.write(StringSpan(unsafe_from_utf8=bytes[chunk_start:i]))

        if b == 0x22:
            writer.write('\\"')
        elif b == 0x5C:
            writer.write("\\\\")
        elif b == 0x08:
            writer.write("\\b")
        elif b == 0x0C:
            writer.write("\\f")
        elif b == 0x0A:
            writer.write("\\n")
        elif b == 0x0D:
            writer.write("\\r")
        elif b == 0x09:
            writer.write("\\t")
        else:
            var hi = (b >> 4) & 0x0F
            var lo = b & 0x0F
            writer.write("\\u00", _hex_nibble(hi), _hex_nibble(lo))

        chunk_start = i + 1

    if chunk_start < n:
        writer.write(StringSpan(unsafe_from_utf8=bytes[chunk_start:n]))


def escape_json_string(text: String) -> String:
    """Return text escaped according to RFC 8259 (without surrounding quotes).
    """
    var out = String()
    write_json_escaped(out, text)
    return out^


def count_deduplicated_errors_warnings(
    diag: DiagnosticEngine,
) -> Tuple[Int, Int]:
    """Count committed errors and warnings over deduplicated diagnostics."""
    var indices = diag.deduplicated_committed_indices()
    var errors = 0
    var warnings = 0
    for i in range(len(indices)):
        var sev = diag.records[Int(indices[i])].severity
        if sev == DiagnosticSeverity.error:
            errors += 1
        elif sev == DiagnosticSeverity.warning:
            warnings += 1
    return (errors, warnings)


def render_json(exit_code: Int, errors: Int, warnings: Int) -> String:
    """Render deterministic JSON Schema v1 payload without diagnostics."""
    var out = String()
    out.write('{"schema_version":1,"tool":"')
    write_json_escaped(out, "mo-check")
    out.write(
        '","exit_code":',
        exit_code,
        ',"summary":{"errors":',
        errors,
        ',"warnings":',
        warnings,
        '},"diagnostics":[]}',
    )
    return out^


def _build_line_indices(file_sources: List[String]) -> List[FileLineIndex]:
    var out = List[FileLineIndex](capacity=len(file_sources))
    for i in range(len(file_sources)):
        out.append(FileLineIndex(file_sources[i]))
    return out^


def _resolve_span_loc(
    span: FileSpan,
    file_paths: List[String],
    line_indices: List[FileLineIndex],
) -> Tuple[String, UInt32, UInt32, Int, Int, Int]:
    """Resolve `FileSpan` safely, clamping `FileSpan.INVALID` to `("<unknown>", 0, 0, 1, 1, -1)`.
    """
    if (
        not span.file.is_valid()
        or Int(span.file.raw) >= len(file_paths)
        or Int(span.file.raw) >= len(line_indices)
    ):
        return (String("<unknown>"), UInt32(0), UInt32(0), 1, 1, -1)
    var idx = Int(span.file.raw)
    var safe_start = (
        UInt32(0) if span.start_byte
        == FileSpan.INVALID.start_byte else span.start_byte
    )
    var safe_end = (
        safe_start if span.end_byte
        == FileSpan.INVALID.end_byte else span.end_byte
    )
    if safe_end < safe_start:
        safe_end = safe_start
    var lc = line_indices[idx].line_col(safe_start)
    return (
        file_paths[idx].copy(),
        safe_start,
        safe_end,
        Int(lc[0]),
        Int(lc[1]),
        idx,
    )


def _write_json_span(
    mut out: String,
    span: FileSpan,
    file_paths: List[String],
    line_indices: List[FileLineIndex],
):
    var loc = _resolve_span_loc(span, file_paths, line_indices)
    out.write('{"file":"')
    write_json_escaped(out, loc[0])
    out.write(
        '","start_byte":',
        loc[1],
        ',"end_byte":',
        loc[2],
        ',"line":',
        loc[3],
        ',"col":',
        loc[4],
        "}",
    )


def render_json_diagnostics(
    exit_code: Int,
    errors: Int,
    warnings: Int,
    diag: DiagnosticEngine,
    file_paths: List[String],
    file_sources: List[String],
) -> String:
    """Render deterministic Schema v1 JSON output including ordered deduplicated diagnostics.
    """
    var out = String()
    out.write('{"schema_version":1,"tool":"')
    write_json_escaped(out, "mo-check")
    out.write(
        '","exit_code":',
        exit_code,
        ',"summary":{"errors":',
        errors,
        ',"warnings":',
        warnings,
        '},"diagnostics":[',
    )

    var line_indices = _build_line_indices(file_sources)
    var indices = diag.ordered_deduplicated_indices(file_paths)
    for i in range(len(indices)):
        if i > 0:
            out.write(",")
        ref rec = diag.records[Int(indices[i])]
        out.write(
            '{"id":',
            rec.id.raw,
            ',"severity":"',
            rec.severity.as_str(),
            '","code":"',
        )
        write_json_escaped(out, rec.code)
        out.write('","message":"')
        write_json_escaped(out, rec.message)
        out.write('","custom_else_message":')
        if case .some(custom_msg) = rec.custom_else_msg:
            out.write('"')
            write_json_escaped(out, custom_msg)
            out.write('"')
        else:
            out.write("null")
        out.write(',"span":')
        _write_json_span(out, rec.span, file_paths, line_indices)
        out.write(',"notes":[')
        for n_idx in range(len(rec.notes)):
            if n_idx > 0:
                out.write(",")
            ref note = rec.notes[n_idx]
            out.write('{"span":')
            _write_json_span(out, note.span, file_paths, line_indices)
            out.write(',"message":"')
            write_json_escaped(out, note.message)
            out.write('"}')
        out.write("]}")

    out.write("]}")
    return out^


def _repeat_ascii(ch: StaticString, count: Int) -> String:
    var out = String()
    for _ in range(count):
        out.write(ch)
    return out^


def _make_caret_prefix(line_str: String, col0: Int) -> String:
    var out = String()
    var bytes = line_str.as_bytes()
    var lim = min(col0, len(bytes))
    for i in range(lim):
        if bytes[i] == UInt8(ord("\t")):
            out.write("\t")
        else:
            out.write(" ")
    return out^


def _write_human_source_snippet(
    mut out: String,
    file_idx: Int,
    safe_start: UInt32,
    safe_end: UInt32,
    line: Int,
    col: Int,
    file_sources: List[String],
    line_indices: List[FileLineIndex],
):
    if (
        file_idx < 0
        or file_idx >= len(file_sources)
        or file_idx >= len(line_indices)
    ):
        return
    var line_str = line_indices[file_idx].line_text(
        file_sources[file_idx], line
    )
    if line_str.byte_length() == 0:
        return
    var ln_str = String(line)
    var gutter_pad = _repeat_ascii(" ", ln_str.byte_length())
    out.write(" ", ln_str, " | ", line_str, "\n")

    var col0 = col - 1
    if col0 < 0:
        col0 = 0
    var line_len = line_str.byte_length()
    if col0 > line_len:
        col0 = line_len
    var span_len = 1
    if safe_end > safe_start:
        var diff = Int(safe_end - safe_start)
        if diff > 1:
            span_len = diff
    var max_len = line_len - col0
    if max_len < 1:
        max_len = 1
    if span_len > max_len:
        span_len = max_len
    if span_len > 120:
        span_len = 120

    var prefix = _make_caret_prefix(line_str, col0)
    out.write(" ", gutter_pad, " | ", prefix, "^")
    if span_len > 1:
        out.write(_repeat_ascii("~", span_len - 1))
    out.write("\n")


def render_human_diagnostics(
    target_count: Int,
    errors: Int,
    warnings: Int,
    diag: DiagnosticEngine,
    file_paths: List[String],
    file_sources: List[String],
) -> String:
    """Render deterministic human-readable diagnostics with source snippets, carets, and notes.
    """
    var out = String()
    var line_indices = _build_line_indices(file_sources)
    var indices = diag.ordered_deduplicated_indices(file_paths)
    for i in range(len(indices)):
        ref rec = diag.records[Int(indices[i])]
        var loc = _resolve_span_loc(rec.span, file_paths, line_indices)
        out.write(
            loc[0],
            ":",
            loc[3],
            ":",
            loc[4],
            ": ",
            rec.severity.as_str(),
            " [",
            rec.code,
            "]: ",
            rec.message,
        )
        if case .some(custom_msg) = rec.custom_else_msg:
            if custom_msg.byte_length() > 0 and custom_msg not in rec.message:
                out.write(" (else: ", custom_msg, ")")
        out.write("\n")
        _write_human_source_snippet(
            out,
            loc[5],
            loc[1],
            loc[2],
            loc[3],
            loc[4],
            file_sources,
            line_indices,
        )
        for n_idx in range(len(rec.notes)):
            ref note = rec.notes[n_idx]
            var nloc = _resolve_span_loc(note.span, file_paths, line_indices)
            out.write(
                "  note: ",
                nloc[0],
                ":",
                nloc[3],
                ":",
                nloc[4],
                ": ",
                note.message,
                "\n",
            )

    out.write(
        "Checked ",
        target_count,
        " target(s): ",
        errors,
        " error(s), ",
        warnings,
        " warning(s)",
    )
    return out^
