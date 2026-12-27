"""Diagnostics model, indeterminate-error suppression, dedup, sort, and human/JSON v1 renderers."""

from std.collections import Dict, List, Optional
from std.hash import Hashable, Hasher

from mo_v4.base.ids import DiagId


@fieldwise_init
struct Severity(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Diagnostic severity ordered `ERROR < WARNING < NOTE` for deterministic sorting."""

    var code: UInt8

    comptime ERROR = Self(0)
    comptime WARNING = Self(1)
    comptime NOTE = Self(2)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "error"
        if self.code == 1:
            return "warning"
        if self.code == 2:
            return "note"
        return "note"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


struct TextSpan(Copyable, Equatable, Hashable, Movable, Writable):
    """Resolved diagnostic source span using 1-based `line` and `col` for CLI/JSON v1."""

    var file_path: String
    var start_byte: UInt32
    var end_byte: UInt32
    var line: UInt32
    var col: UInt32

    def __init__(
        out self,
        file_path: String = "",
        start_byte: UInt32 = UInt32(0),
        end_byte: UInt32 = UInt32(0),
        line: UInt32 = UInt32(1),
        col: UInt32 = UInt32(1),
    ):
        self.file_path = file_path
        self.start_byte = start_byte
        self.end_byte = end_byte if end_byte >= start_byte else start_byte
        self.line = line
        self.col = col

    @staticmethod
    def unknown() -> Self:
        return Self(String("<unknown>"), UInt32(0), UInt32(0), UInt32(1), UInt32(1))

    def __eq__(self, rhs: Self) -> Bool:
        return (
            self.file_path == rhs.file_path
            and self.start_byte == rhs.start_byte
            and self.end_byte == rhs.end_byte
            and self.line == rhs.line
            and self.col == rhs.col
        )

    def __hash__[H: Hasher](self, mut hasher: H):
        hasher.update(self.file_path.as_bytes())
        self.start_byte.__hash__(hasher)
        self.end_byte.__hash__(hasher)
        self.line.__hash__(hasher)
        self.col.__hash__(hasher)

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.file_path, ":", self.line, ":", self.col)


struct DiagNote(Copyable, Equatable, Movable):
    """Secondary note attached to a `Diagnostic`."""

    var message: String
    var span: TextSpan

    def __init__(out self, message: String, span: TextSpan):
        self.message = message
        self.span = span.copy()

    def __eq__(self, rhs: Self) -> Bool:
        return self.message == rhs.message and self.span == rhs.span


struct DiagFixIt(Copyable, Equatable, Movable):
    """Replacement edit suggested alongside a `Diagnostic`."""

    var start_line: UInt32
    var start_col: UInt32
    var end_line: UInt32
    var end_col: UInt32
    var text: String

    def __init__(
        out self,
        start_line: UInt32 = UInt32(1),
        start_col: UInt32 = UInt32(1),
        end_line: UInt32 = UInt32(1),
        end_col: UInt32 = UInt32(1),
        text: String = "",
    ):
        self.start_line = start_line
        self.start_col = start_col
        self.end_line = end_line
        self.end_col = end_col
        self.text = text

    def __eq__(self, rhs: Self) -> Bool:
        return (
            self.start_line == rhs.start_line
            and self.start_col == rhs.start_col
            and self.end_line == rhs.end_line
            and self.end_col == rhs.end_col
            and self.text == rhs.text
        )


struct Diagnostic(Copyable, Equatable, Movable):
    """Structured diagnostic record with cascade-suppression flag and optional fix-its."""

    var id: DiagId
    var severity: Severity
    var code: String
    var message: String
    var span: TextSpan
    var notes: List[DiagNote]
    var depends_on_indeterminate: Bool
    var custom_else_message: Optional[String]
    var fix_its: List[DiagFixIt]

    def __init__(
        out self,
        id: DiagId,
        severity: Severity,
        code: String,
        message: String,
        span: TextSpan,
        notes: List[DiagNote] = List[DiagNote](),
        depends_on_indeterminate: Bool = False,
        custom_else_message: Optional[String] = None,
        fix_its: List[DiagFixIt] = List[DiagFixIt](),
    ):
        self.id = id
        self.severity = severity
        self.code = code
        self.message = message
        self.span = span.copy()
        self.notes = notes.copy()
        self.depends_on_indeterminate = depends_on_indeterminate
        self.custom_else_message = custom_else_message.copy()
        self.fix_its = fix_its.copy()

    def __eq__(self, rhs: Self) -> Bool:
        if (
            self.id != rhs.id
            or self.severity != rhs.severity
            or self.code != rhs.code
            or self.message != rhs.message
            or self.span != rhs.span
            or self.depends_on_indeterminate != rhs.depends_on_indeterminate
            or self.custom_else_message != rhs.custom_else_message
            or len(self.notes) != len(rhs.notes)
            or len(self.fix_its) != len(rhs.fix_its)
        ):
            return False
        for i in range(len(self.notes)):
            if self.notes[i] != rhs.notes[i]:
                return False
        for i in range(len(self.fix_its)):
            if self.fix_its[i] != rhs.fix_its[i]:
                return False
        return True


def _hex_nibble(n: Byte) -> StaticString:
    if n == 0:
        return "0"
    if n == 1:
        return "1"
    if n == 2:
        return "2"
    if n == 3:
        return "3"
    if n == 4:
        return "4"
    if n == 5:
        return "5"
    if n == 6:
        return "6"
    if n == 7:
        return "7"
    if n == 8:
        return "8"
    if n == 9:
        return "9"
    if n == 10:
        return "a"
    if n == 11:
        return "b"
    if n == 12:
        return "c"
    if n == 13:
        return "d"
    if n == 14:
        return "e"
    return "f"


def write_json_escaped(mut writer: Some[Writer], text: String):
    """Write `text` with RFC 8259 JSON string escaping (without surrounding quotes)."""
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
    """Return `text` escaped per RFC 8259 (without surrounding quotes)."""
    var out = String()
    write_json_escaped(out, text)
    return out^


def _cmp_str(a: String, b: String) -> Int:
    var ab = a.as_bytes()
    var bb = b.as_bytes()
    var na = len(ab)
    var nb = len(bb)
    var lim = na if na < nb else nb
    for i in range(lim):
        if ab[i] < bb[i]:
            return -1
        if ab[i] > bb[i]:
            return 1
    if na < nb:
        return -1
    if na > nb:
        return 1
    return 0


def _cmp_diag(a: Diagnostic, b: Diagnostic) -> Int:
    var c = _cmp_str(a.span.file_path, b.span.file_path)
    if c != 0:
        return c
    if a.span.line != b.span.line:
        return -1 if a.span.line < b.span.line else 1
    if a.span.col != b.span.col:
        return -1 if a.span.col < b.span.col else 1
    if a.severity.code != b.severity.code:
        return -1 if a.severity.code < b.severity.code else 1
    c = _cmp_str(a.code, b.code)
    if c != 0:
        return c
    c = _cmp_str(a.message, b.message)
    if c != 0:
        return c
    var a_has_note = 0 if len(a.notes) > 0 else 1
    var b_has_note = 0 if len(b.notes) > 0 else 1
    if a_has_note != b_has_note:
        return -1 if a_has_note < b_has_note else 1
    if a_has_note == 0:
        c = _cmp_str(a.notes[0].span.file_path, b.notes[0].span.file_path)
        if c != 0:
            return c
        if a.notes[0].span.line != b.notes[0].span.line:
            return -1 if a.notes[0].span.line < b.notes[0].span.line else 1
        if a.notes[0].span.col != b.notes[0].span.col:
            return -1 if a.notes[0].span.col < b.notes[0].span.col else 1
    return 0


def _same_dedup_key(a: Diagnostic, b: Diagnostic) -> Bool:
    if (
        a.span.file_path != b.span.file_path
        or a.span.line != b.span.line
        or a.span.col != b.span.col
        or a.severity != b.severity
        or a.code != b.code
        or a.message != b.message
    ):
        return False
    if (
        len(a.notes) > 0
        and len(b.notes) > 0
        and (
            a.notes[0].span.file_path != b.notes[0].span.file_path
            or a.notes[0].span.line != b.notes[0].span.line
            or a.notes[0].span.col != b.notes[0].span.col
        )
    ):
        return False
    return True


def _sort_indices(records: List[Diagnostic], mut indices: List[Int]):
    """In-place deterministic iterative quicksort over `indices`."""
    var n = len(indices)
    if n <= 1:
        return
    var stack_lo = List[Int]()
    var stack_hi = List[Int]()
    stack_lo.append(0)
    stack_hi.append(n - 1)
    while len(stack_lo) > 0:
        var lo = stack_lo.pop()
        var hi = stack_hi.pop()
        if hi - lo <= 16:
            for i in range(lo + 1, hi + 1):
                var key = indices[i]
                var j = i - 1
                while j >= lo and _cmp_diag(records[indices[j]], records[key]) > 0:
                    indices[j + 1] = indices[j]
                    j -= 1
                indices[j + 1] = key
            continue
        var mid = lo + (hi - lo) // 2
        var pivot = indices[mid]
        var i = lo
        var j = hi
        while i <= j:
            while _cmp_diag(records[indices[i]], records[pivot]) < 0:
                i += 1
            while _cmp_diag(records[indices[j]], records[pivot]) > 0:
                j -= 1
            if i <= j:
                var tmp = indices[i]
                indices[i] = indices[j]
                indices[j] = tmp
                i += 1
                j -= 1
        if lo < j:
            stack_lo.append(lo)
            stack_hi.append(j)
        if i < hi:
            stack_lo.append(i)
            stack_hi.append(hi)


def _write_json_span(mut out: String, span: TextSpan):
    var file_out = (
        span.file_path if span.file_path.byte_length() > 0 else String("<unknown>")
    )
    out.write('{"file":"')
    write_json_escaped(out, file_out)
    out.write(
        '","start_byte":',
        span.start_byte,
        ',"end_byte":',
        span.end_byte,
        ',"line":',
        span.line,
        ',"col":',
        span.col,
        "}",
    )


struct DiagnosticEngine(Copyable, Movable):
    """Collects diagnostics, suppresses indeterminate-dependent errors, deduplicates, sorts, and renders."""

    var records: List[Diagnostic]
    var _next_id: UInt32
    var suppressed_count: Int

    def __init__(out self):
        self.records = List[Diagnostic]()
        self._next_id = UInt32(0)
        self.suppressed_count = 0

    def emit(mut self, var diag: Diagnostic) -> DiagId:
        """Record a diagnostic, dropping any `ERROR` with `depends_on_indeterminate == True`."""
        if diag.severity == Severity.ERROR and diag.depends_on_indeterminate:
            self.suppressed_count += 1
            return DiagId.INVALID
        if not diag.id.is_valid():
            diag.id = DiagId(self._next_id)
            self._next_id += UInt32(1)
        elif diag.id.raw >= self._next_id:
            self._next_id = diag.id.raw + UInt32(1)
        var assigned = diag.id
        self.records.append(diag^)
        return assigned

    def emit_error(
        mut self,
        code: String,
        message: String,
        span: TextSpan,
        notes: List[DiagNote] = List[DiagNote](),
        depends_on_indeterminate: Bool = False,
        custom_else_message: Optional[String] = None,
        fix_its: List[DiagFixIt] = List[DiagFixIt](),
    ) -> DiagId:
        return self.emit(
            Diagnostic(
                DiagId.INVALID,
                Severity.ERROR,
                code,
                message,
                span,
                notes,
                depends_on_indeterminate,
                custom_else_message,
                fix_its,
            )
        )

    def emit_warning(
        mut self,
        code: String,
        message: String,
        span: TextSpan,
        notes: List[DiagNote] = List[DiagNote](),
        depends_on_indeterminate: Bool = False,
        fix_its: List[DiagFixIt] = List[DiagFixIt](),
    ) -> DiagId:
        return self.emit(
            Diagnostic(
                DiagId.INVALID,
                Severity.WARNING,
                code,
                message,
                span,
                notes,
                depends_on_indeterminate,
                None,
                fix_its,
            )
        )

    def apply_warning_policy(
        mut self, disable_warnings: Bool, warnings_as_errors: Bool
    ):
        """Apply `--disable-warnings` or `-Werror` (`--warnings-as-errors`) to recorded diagnostics."""
        if not disable_warnings and not warnings_as_errors:
            return
        if disable_warnings:
            var kept = List[Diagnostic](capacity=len(self.records))
            for i in range(len(self.records)):
                if self.records[i].severity == Severity.WARNING:
                    continue
                kept.append(self.records[i].copy())
            self.records = kept^
            return
        for i in range(len(self.records)):
            if self.records[i].severity == Severity.WARNING:
                self.records[i].severity = Severity.ERROR

    def emit_note(
        mut self,
        code: String,
        message: String,
        span: TextSpan,
    ) -> DiagId:
        return self.emit(
            Diagnostic(
                DiagId.INVALID,
                Severity.NOTE,
                code,
                message,
                span,
            )
        )

    def ordered_deduplicated_indices(self) -> List[Int]:
        """Return indices of active diagnostics sorted and deduplicated deterministically."""
        var indices = List[Int](capacity=len(self.records))
        for i in range(len(self.records)):
            if (
                self.records[i].severity == Severity.ERROR
                and self.records[i].depends_on_indeterminate
            ):
                continue
            indices.append(i)
        _sort_indices(self.records, indices)
        var out = List[Int](capacity=len(indices))
        for i in range(len(indices)):
            var idx = indices[i]
            if len(out) > 0 and _same_dedup_key(
                self.records[out[len(out) - 1]], self.records[idx]
            ):
                continue
            out.append(idx)
        return out^

    def ordered_deduplicated(self) -> List[Diagnostic]:
        var indices = self.ordered_deduplicated_indices()
        var out = List[Diagnostic](capacity=len(indices))
        for i in range(len(indices)):
            out.append(self.records[indices[i]].copy())
        return out^

    def counts(self) -> Tuple[Int, Int]:
        """Return `(errors, warnings)` over ordered deduplicated diagnostics."""
        var indices = self.ordered_deduplicated_indices()
        var errors = 0
        var warnings = 0
        for i in range(len(indices)):
            var sev = self.records[indices[i]].severity
            if sev == Severity.ERROR:
                errors += 1
            elif sev == Severity.WARNING:
                warnings += 1
        return (errors, warnings)

    def error_count(self) -> Int:
        return self.counts()[0]

    def warning_count(self) -> Int:
        return self.counts()[1]

    def has_errors(self) -> Bool:
        return self.error_count() > 0

    def render_human(self, max_notes_per_diagnostic: Int = 10) -> String:
        """Render sorted, deduplicated diagnostics in human-readable CLI format."""
        var indices = self.ordered_deduplicated_indices()
        var errors = 0
        var warnings = 0
        var out = String()
        for i in range(len(indices)):
            ref rec = self.records[indices[i]]
            if rec.severity == Severity.ERROR:
                errors += 1
            elif rec.severity == Severity.WARNING:
                warnings += 1
            var file_out = (
                rec.span.file_path
                if rec.span.file_path.byte_length() > 0
                else String("<unknown>")
            )
            out.write(
                file_out,
                ":",
                rec.span.line,
                ":",
                rec.span.col,
                ": ",
                rec.severity.as_str(),
                " [",
                rec.code,
                "]: ",
                rec.message,
            )
            if case .some(ref custom_msg) = rec.custom_else_message:
                if (
                    custom_msg.byte_length() > 0
                    and custom_msg not in rec.message
                ):
                    out.write(" (else: ", custom_msg, ")")
            out.write("\n")
            var total_notes = len(rec.notes)
            var shown_notes = total_notes
            if max_notes_per_diagnostic >= 0 and total_notes > max_notes_per_diagnostic:
                shown_notes = max_notes_per_diagnostic
            for n_idx in range(shown_notes):
                ref note = rec.notes[n_idx]
                var nfile = (
                    note.span.file_path
                    if note.span.file_path.byte_length() > 0
                    else String("<unknown>")
                )
                out.write(
                    "  note: ",
                    nfile,
                    ":",
                    note.span.line,
                    ":",
                    note.span.col,
                    ": ",
                    note.message,
                    "\n",
                )
            if shown_notes < total_notes:
                var omitted = total_notes - shown_notes
                out.write(
                    "  note: ",
                    file_out,
                    ":",
                    rec.span.line,
                    ":",
                    rec.span.col,
                    ": ",
                    omitted,
                    " more notes omitted\n",
                )
        out.write(errors, " error(s), ", warnings, " warning(s)")
        return out^

    def render_json_v1(
        self,
        exit_code: Int,
        tool: String = "mo-check",
        max_notes_per_diagnostic: Int = 10,
        files_checked: Int = -1,
    ) -> String:
        """Render deterministic JSON Schema v1 output matching `README.md`."""
        var indices = self.ordered_deduplicated_indices()
        var errors = 0
        var warnings = 0
        for i in range(len(indices)):
            var sev = self.records[indices[i]].severity
            if sev == Severity.ERROR:
                errors += 1
            elif sev == Severity.WARNING:
                warnings += 1

        var out = String()
        out.write('{"schema_version":1,"tool":"')
        write_json_escaped(out, tool)
        out.write(
            '","exit_code":',
            exit_code,
            ',"summary":{"errors":',
            errors,
            ',"warnings":',
            warnings,
        )
        if files_checked >= 0:
            out.write(',"files":', files_checked)
        out.write('},"diagnostics":[')
        for i in range(len(indices)):
            if i > 0:
                out.write(",")
            ref rec = self.records[indices[i]]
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
            if case .some(ref custom_msg) = rec.custom_else_message:
                out.write('"')
                write_json_escaped(out, custom_msg)
                out.write('"')
            else:
                out.write("null")
            out.write(',"span":')
            _write_json_span(out, rec.span)
            out.write(',"notes":[')
            var total_notes = len(rec.notes)
            var shown_notes = total_notes
            if max_notes_per_diagnostic >= 0 and total_notes > max_notes_per_diagnostic:
                shown_notes = max_notes_per_diagnostic
            for n_idx in range(shown_notes):
                if n_idx > 0:
                    out.write(",")
                ref note = rec.notes[n_idx]
                out.write('{"span":')
                _write_json_span(out, note.span)
                out.write(',"message":"')
                write_json_escaped(out, note.message)
                out.write('"}')
            if shown_notes < total_notes:
                if shown_notes > 0:
                    out.write(",")
                var omitted = total_notes - shown_notes
                out.write('{"span":')
                _write_json_span(out, rec.span)
                out.write(',"message":"')
                out.write(omitted, " more notes omitted")
                out.write('"}')
            out.write("]}")
        out.write("]}")
        return out^

    def render_modular_json(
        self,
        file_sources: Dict[String, String] = Dict[String, String](),
        max_notes_per_diagnostic: Int = 10,
    ) -> String:
        """Render upstream Modular `--diagnostic-format json` NDJSON records."""
        var indices = self.ordered_deduplicated_indices()
        var out = String()
        var emitted = 0
        for i in range(len(indices)):
            ref rec = self.records[indices[i]]
            var file_out = (
                rec.span.file_path
                if rec.span.file_path.byte_length() > 0
                else String("<unknown>")
            )
            var line_text = String("")
            if case .some(ref src_text) = file_sources.find(file_out):
                line_text = _extract_source_line(src_text, rec.span.line)
            if emitted > 0:
                out.write("\n")
            _write_modular_diag_record(
                out,
                file_out,
                rec.span.line,
                rec.span.col,
                line_text,
                rec.severity.as_str(),
                rec.message,
                rec.fix_its,
            )
            emitted += 1
            var total_notes = len(rec.notes)
            var shown_notes = total_notes
            if max_notes_per_diagnostic >= 0 and total_notes > max_notes_per_diagnostic:
                shown_notes = max_notes_per_diagnostic
            var empty_fixits = List[DiagFixIt]()
            for n_idx in range(shown_notes):
                ref note = rec.notes[n_idx]
                var nfile = (
                    note.span.file_path
                    if note.span.file_path.byte_length() > 0
                    else String("<unknown>")
                )
                var nline_text = String("")
                if case .some(ref nsrc_text) = file_sources.find(nfile):
                    nline_text = _extract_source_line(nsrc_text, note.span.line)
                out.write("\n")
                _write_modular_diag_record(
                    out,
                    nfile,
                    note.span.line,
                    note.span.col,
                    nline_text,
                    "note",
                    note.message,
                    empty_fixits,
                )
                emitted += 1
            if shown_notes < total_notes:
                var omitted = total_notes - shown_notes
                out.write("\n")
                _write_modular_diag_record(
                    out,
                    file_out,
                    rec.span.line,
                    rec.span.col,
                    line_text,
                    "note",
                    String(omitted, " more notes omitted"),
                    empty_fixits,
                )
                emitted += 1
        return out^


def _extract_source_line(src: String, line1: UInt32) -> String:
    if line1 == UInt32(0):
        return String("")
    var bs = src.as_bytes()
    var n = len(bs)
    var cur_line: UInt32 = 1
    var start = 0
    for i in range(n):
        if cur_line == line1:
            start = i
            var end = i
            while end < n and bs[end] != UInt8(ord("\n")) and bs[end] != UInt8(ord("\r")):
                end += 1
            return String(src[byte=start:end])
        if bs[i] == UInt8(ord("\n")):
            cur_line += UInt32(1)
    if cur_line == line1 and start < n:
        return String(src[byte=start:n])
    return String("")


def _write_modular_diag_record(
    mut out: String,
    file_path: String,
    line: UInt32,
    col: UInt32,
    line_text: String,
    kind: StaticString,
    message: String,
    fix_its: List[DiagFixIt],
):
    out.write('{"diagnostic":{"file":"')
    write_json_escaped(out, file_path)
    out.write('","fixIts":[')
    for fi in range(len(fix_its)):
        if fi > 0:
            out.write(",")
        ref fx = fix_its[fi]
        out.write(
            '{"end":{"column":',
            fx.end_col,
            ',"line":',
            fx.end_line,
            '},"start":{"column":',
            fx.start_col,
            ',"line":',
            fx.start_line,
            '},"text":"',
        )
        write_json_escaped(out, fx.text)
        out.write('"}')
    out.write(
        '],"location":{"column":',
        col,
        ',"line":',
        line,
        ',"text":"',
    )
    write_json_escaped(out, line_text)
    out.write('"},"kind":"', kind, '","message":"')
    write_json_escaped(out, message)
    out.write('"}}')
