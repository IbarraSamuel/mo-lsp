"""LSP 3.17 notebook document state & bijective cell <-> virtual-file translation.

Layer: `mo_v4.lsp` (imports only `base`, `mojoc_base`, and `lsp.protocol`).
Concatenates Mojo code cells of an open notebook into one dot-prefixed virtual
`.mojo` document so all cross-cell diagnostics, hover, definition, references,
completion, rename, semantic tokens, folding, and workspace symbols operate on a
single coherent compilation unit.
"""

from std.collections import Dict, List, Optional, Set
from std.os.path import basename, dirname

from mo_v4.base import (
    FileLineIndex,
    LspPosition,
    LspRange,
    fnv1a_64_str,
)
from mo_v4.lsp.protocol import (
    LspDiagnostic,
    LspLocation,
    LspWorkspaceEdit,
    NotebookCellOpenParam,
    NotebookCellTextChange,
    NotebookDidChangeParams,
    NotebookDidOpenParams,
    TextDocumentContentChange,
    apply_content_changes,
    uri_to_fs_path,
)
from mo_v4.mojoc_base import format_hex_u64


comptime NOTEBOOK_CELL_KIND_MARKUP: Int64 = Int64(1)
comptime NOTEBOOK_CELL_KIND_CODE: Int64 = Int64(2)


struct NotebookCellState(Copyable, Movable):
    """State and virtual line mapping for one cell inside an `OpenNotebook`."""

    var uri: String
    var kind: Int64
    var language_id: String
    var text: String
    var version: Int64
    var is_mojo_code: Bool
    var v_start_line: UInt32
    var v_end_line: UInt32
    var line_count: UInt32

    def __init__(
        out self,
        uri: String,
        kind: Int64,
        language_id: String,
        text: String,
        version: Int64,
    ):
        self.uri = uri.copy()
        self.kind = kind
        self.language_id = language_id.copy()
        self.text = text.copy()
        self.version = version
        self.is_mojo_code = (
            kind == NOTEBOOK_CELL_KIND_CODE and language_id == "mojo"
        )
        self.v_start_line = UInt32(0)
        self.v_end_line = UInt32(0)
        self.line_count = UInt32(0)

    def __init__(out self, *, copy: Self):
        self.uri = copy.uri.copy()
        self.kind = copy.kind
        self.language_id = copy.language_id.copy()
        self.text = copy.text.copy()
        self.version = copy.version
        self.is_mojo_code = copy.is_mojo_code
        self.v_start_line = copy.v_start_line
        self.v_end_line = copy.v_end_line
        self.line_count = copy.line_count


struct NotebookCellDiagSlice(Copyable, Movable):
    """Snapshot entry used by `_AsyncDiagWorker` to map virtual diags back to cells.
    """

    var uri: String
    var version: Int64
    var v_start_line: UInt32
    var v_end_line: UInt32
    var line_count: UInt32
    var last_line_utf16_len: UInt32

    def __init__(
        out self,
        uri: String,
        version: Int64,
        v_start_line: UInt32,
        v_end_line: UInt32,
        line_count: UInt32,
        last_line_utf16_len: UInt32 = UInt32(0),
    ):
        self.uri = uri.copy()
        self.version = version
        self.v_start_line = v_start_line
        self.v_end_line = v_end_line
        self.line_count = line_count
        self.last_line_utf16_len = last_line_utf16_len

    def __init__(out self, *, copy: Self):
        self.uri = copy.uri.copy()
        self.version = copy.version
        self.v_start_line = copy.v_start_line
        self.v_end_line = copy.v_end_line
        self.line_count = copy.line_count
        self.last_line_utf16_len = copy.last_line_utf16_len


def _count_logical_lines(text: String) -> UInt32:
    var bs = text.as_bytes()
    var count: UInt32 = 1
    for i in range(len(bs)):
        if bs[i] == UInt8(ord("\n")):
            count += 1
    return count


def _last_line_utf16_len(text: String) -> UInt32:
    """Return UTF-16 code-unit length of the final logical line of `text`."""
    var bs = text.as_bytes()
    var last_nl = -1
    for i in range(len(bs)):
        if bs[i] == UInt8(ord("\n")):
            last_nl = i
    var start = last_nl + 1
    var end = len(bs)
    if end > start and bs[end - 1] == UInt8(ord("\r")):
        end -= 1
    var units: UInt32 = 0
    var i = start
    while i < end:
        var b = bs[i]
        if b < UInt8(0x80):
            units += 1
            i += 1
        elif b < UInt8(0xE0):
            units += 1
            i += 2
        elif b < UInt8(0xF0):
            units += 1
            i += 3
        else:
            units += 2
            i += 4
    return units


def _strip_notebook_ext(name: String) -> String:
    if name.endswith(".ipynb"):
        return String(name[byte = 0 : name.byte_length() - 6])
    if name.endswith(".mojo"):
        return String(name[byte = 0 : name.byte_length() - 5])
    if name.byte_length() == 0:
        return String("notebook")
    return name.copy()


def _sanitize_nb_base(raw: String) -> String:
    var bs = raw.as_bytes()
    var out = List[UInt8](capacity=len(bs))
    for i in range(len(bs)):
        var b = bs[i]
        var ok = (
            (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
            or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
            or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
            or b == UInt8(ord("_"))
            or b == UInt8(ord("-"))
        )
        out.append(b if ok else UInt8(ord("_")))
    if len(out) == 0:
        return String("notebook")
    var res = String()
    res.write(StringSpan(unsafe_from_utf8=Span(out)))
    return res^


struct OpenNotebook(Copyable, Movable):
    """Tracks an open notebook and its synthesized virtual `.mojo` compilation unit.
    """

    var notebook_uri: String
    var notebook_type: String
    var version: Int64
    var virtual_uri: String
    var virtual_fs_path: String
    var cells: List[NotebookCellState]
    var virtual_source: String
    var virtual_version: Int64

    def __init__(out self, params: NotebookDidOpenParams):
        self.notebook_uri = params.notebook_uri.copy()
        self.notebook_type = params.notebook_type.copy()
        self.version = params.version
        var h = fnv1a_64_str(params.notebook_uri)
        var hex = format_hex_u64(h)
        var fs_opt = uri_to_fs_path(params.notebook_uri)
        var nb_dir = String("")
        var base_raw = String("notebook")
        if case .some(fp) = fs_opt:
            nb_dir = String(dirname(fp))
            base_raw = _strip_notebook_ext(String(basename(fp)))
        else:
            var u = params.notebook_uri
            if case .some(sl) = u.rfind("/"):
                if sl + 1 < u.byte_length():
                    base_raw = _strip_notebook_ext(String(u[byte = sl + 1 :]))
        var base_name = _sanitize_nb_base(base_raw)
        self.virtual_uri = String(
            "mo-notebook://", hex, "/", base_name, ".mojo"
        )
        if nb_dir.byte_length() > 0:
            self.virtual_fs_path = String(nb_dir, "/.mo_nb_", hex, ".mojo")
        else:
            self.virtual_fs_path = String("/.mo_nb_", hex, ".mojo")
        self.cells = List[NotebookCellState](capacity=len(params.cells))
        for i in range(len(params.cells)):
            ref c = params.cells[i]
            self.cells.append(
                NotebookCellState(
                    c.uri, c.kind, c.language_id, c.text, c.version
                )
            )
        self.virtual_source = String("")
        self.virtual_version = Int64(1)
        self.rebuild_virtual_source()

    def __init__(out self, *, copy: Self):
        self.notebook_uri = copy.notebook_uri.copy()
        self.notebook_type = copy.notebook_type.copy()
        self.version = copy.version
        self.virtual_uri = copy.virtual_uri.copy()
        self.virtual_fs_path = copy.virtual_fs_path.copy()
        self.cells = copy.cells.copy()
        self.virtual_source = copy.virtual_source.copy()
        self.virtual_version = copy.virtual_version

    def rebuild_virtual_source(mut self):
        """Recompute concatenated virtual source and per-cell `[v_start_line, v_end_line)`.
        """
        var out = String("")
        var cur_line: UInt32 = 0
        for i in range(len(self.cells)):
            ref c = self.cells[i]
            c.is_mojo_code = (
                c.kind == NOTEBOOK_CELL_KIND_CODE and c.language_id == "mojo"
            )
            if c.is_mojo_code:
                var lc = _count_logical_lines(c.text)
                c.v_start_line = cur_line
                c.line_count = lc
                c.v_end_line = cur_line + lc
                out.write(c.text)
                out.write("\n")
                cur_line += lc
            else:
                c.v_start_line = cur_line
                c.v_end_line = cur_line
                c.line_count = UInt32(0)
        self.virtual_source = out^

    def cell_diag_slices(self) -> List[NotebookCellDiagSlice]:
        var out = List[NotebookCellDiagSlice]()
        for i in range(len(self.cells)):
            ref c = self.cells[i]
            if c.is_mojo_code:
                out.append(
                    NotebookCellDiagSlice(
                        c.uri,
                        c.version,
                        c.v_start_line,
                        c.v_end_line,
                        c.line_count,
                        _last_line_utf16_len(c.text),
                    )
                )
        return out^

    def apply_change(mut self, params: NotebookDidChangeParams) -> List[String]:
        """Apply structure & text changes; return URIs of removed cells."""
        var ignored_deactivated = List[String]()
        return self.apply_change_tracked(params, ignored_deactivated)

    def apply_change_tracked(
        mut self,
        params: NotebookDidChangeParams,
        mut deactivated_uris: List[String],
    ) -> List[String]:
        """Apply structure & text changes; return removed URIs and append surviving cells that flipped from Mojo code to non-Mojo to `deactivated_uris`.
        """
        self.version = params.version
        var prev_mojo_uris = Set[String]()
        for pi in range(len(self.cells)):
            if self.cells[pi].is_mojo_code:
                prev_mojo_uris.add(self.cells[pi].uri.copy())
        var candidate_removed = List[String]()
        for ri in range(len(params.removed_cell_uris)):
            candidate_removed.append(params.removed_cell_uris[ri].copy())

        if params.has_structure:
            var existing_by_uri = Dict[String, NotebookCellState]()
            for ei in range(len(self.cells)):
                existing_by_uri[self.cells[ei].uri] = self.cells[ei].copy()
            var start = params.structure_start
            if start < 0:
                start = 0
            if start > len(self.cells):
                start = len(self.cells)
            var del_n = params.structure_delete_count
            if del_n < 0:
                del_n = 0
            if start + del_n > len(self.cells):
                del_n = len(self.cells) - start
            for di in range(start, start + del_n):
                candidate_removed.append(self.cells[di].uri.copy())
            var next_cells = List[NotebookCellState](
                capacity=len(self.cells) - del_n + len(params.added_cells)
            )
            for i in range(start):
                next_cells.append(self.cells[i].copy())
            for ai in range(len(params.added_cells)):
                ref ac = params.added_cells[ai]
                if not ac.has_open_doc:
                    if case .some(prev) = existing_by_uri.find(ac.uri):
                        next_cells.append(
                            NotebookCellState(
                                prev.uri,
                                ac.kind,
                                prev.language_id,
                                prev.text,
                                prev.version,
                            )
                        )
                        continue
                next_cells.append(
                    NotebookCellState(
                        ac.uri, ac.kind, ac.language_id, ac.text, ac.version
                    )
                )
            for i in range(start + del_n, len(self.cells)):
                next_cells.append(self.cells[i].copy())
            self.cells = next_cells^

        for ti in range(len(params.text_changes)):
            ref tc = params.text_changes[ti]
            for ci in range(len(self.cells)):
                if self.cells[ci].uri == tc.uri:
                    self.cells[ci].text = apply_content_changes(
                        self.cells[ci].text, tc.changes
                    )
                    self.cells[ci].version = tc.version
                    break

        var surviving = Set[String]()
        for si in range(len(self.cells)):
            surviving.add(self.cells[si].uri.copy())
        var removed = List[String]()
        var seen_removed = Set[String]()
        for ri in range(len(candidate_removed)):
            var u = candidate_removed[ri]
            if u not in surviving and u not in seen_removed:
                seen_removed.add(u.copy())
                removed.append(u^)

        self.virtual_version += Int64(1)
        self.rebuild_virtual_source()
        var surviving_mojo = Set[String]()
        for si in range(len(self.cells)):
            if self.cells[si].is_mojo_code:
                surviving_mojo.add(self.cells[si].uri.copy())
        var seen_deactivated = Set[String]()
        for si in range(len(self.cells)):
            var u = self.cells[si].uri
            if (
                u in prev_mojo_uris
                and u not in surviving_mojo
                and u not in seen_deactivated
            ):
                seen_deactivated.add(u.copy())
                deactivated_uris.append(u^)
        return removed^

    def find_cell_index(self, cell_uri: String) -> Int:
        for i in range(len(self.cells)):
            if self.cells[i].uri == cell_uri:
                return i
        return -1

    def cell_to_virtual_pos(
        self, cell_uri: String, pos: LspPosition
    ) -> Optional[LspPosition]:
        var idx = self.find_cell_index(cell_uri)
        if idx < 0:
            return None
        ref c = self.cells[idx]
        if not c.is_mojo_code or c.line_count == UInt32(0):
            return None
        if pos.line >= c.line_count:
            return None
        return Optional(LspPosition(c.v_start_line + pos.line, pos.col))

    def cell_to_virtual_range(
        self, cell_uri: String, rng: LspRange
    ) -> Optional[LspRange]:
        var s = self.cell_to_virtual_pos(cell_uri, rng.start)
        var e = self.cell_to_virtual_pos(cell_uri, rng.end)
        if not s or not e:
            return None
        return Optional(LspRange(s.value(), e.value()))

    def virtual_pos_to_cell(
        self, pos: LspPosition
    ) -> Optional[Tuple[String, LspPosition]]:
        for i in range(len(self.cells)):
            ref c = self.cells[i]
            if not c.is_mojo_code:
                continue
            if pos.line >= c.v_start_line and pos.line < c.v_end_line:
                return Optional(
                    (
                        c.uri.copy(),
                        LspPosition(pos.line - c.v_start_line, pos.col),
                    )
                )
        return None

    def virtual_range_to_cell(
        self, rng: LspRange
    ) -> Optional[Tuple[String, LspRange]]:
        for i in range(len(self.cells)):
            ref c = self.cells[i]
            if not c.is_mojo_code or c.line_count == UInt32(0):
                continue
            if (
                rng.start.line >= c.v_start_line
                and rng.start.line < c.v_end_line
            ):
                var s_line = rng.start.line - c.v_start_line
                var e_line: UInt32
                var e_col: UInt32
                if (
                    rng.end.line < c.v_end_line
                    and rng.end.line >= c.v_start_line
                ):
                    e_line = rng.end.line - c.v_start_line
                    e_col = rng.end.col
                elif rng.end.line < c.v_start_line:
                    e_line = s_line
                    e_col = rng.start.col
                else:
                    e_line = c.line_count - UInt32(1)
                    e_col = _last_line_utf16_len(c.text)
                if e_line < s_line:
                    e_line = s_line
                    e_col = rng.start.col
                elif e_line == s_line and e_col < rng.start.col:
                    e_col = rng.start.col
                return Optional(
                    (
                        c.uri.copy(),
                        LspRange(
                            LspPosition(s_line, rng.start.col),
                            LspPosition(e_line, e_col),
                        ),
                    )
                )
        return None

    def translate_location(self, loc: LspLocation) -> LspLocation:
        if (
            loc.file_path == self.virtual_uri
            or loc.file_path == self.virtual_fs_path
        ):
            if case .some(mapped) = self.virtual_range_to_cell(loc.range):
                return LspLocation(mapped[0], mapped[1])
        return loc.copy()


def partition_diagnostics_by_cell(
    cells: List[NotebookCellDiagSlice],
    diags: List[LspDiagnostic],
) -> List[Tuple[String, Int64, List[LspDiagnostic]]]:
    """Partition virtual-document diagnostics back into per-cell lists.

    Every Mojo code cell appears in the result (with an empty list when clean)
    so clients clear stale diagnostics on fixed cells.
    """
    var out = List[Tuple[String, Int64, List[LspDiagnostic]]](
        capacity=len(cells)
    )
    for ci in range(len(cells)):
        out.append(
            (cells[ci].uri.copy(), cells[ci].version, List[LspDiagnostic]())
        )

    for di in range(len(diags)):
        ref d = diags[di]
        var placed = False
        for ci in range(len(cells)):
            ref c = cells[ci]
            if c.line_count == UInt32(0):
                continue
            if (
                d.range.start.line >= c.v_start_line
                and d.range.start.line < c.v_end_line
            ):
                var s_line = d.range.start.line - c.v_start_line
                var e_line: UInt32
                var e_col: UInt32
                if (
                    d.range.end.line >= c.v_start_line
                    and d.range.end.line < c.v_end_line
                ):
                    e_line = d.range.end.line - c.v_start_line
                    e_col = d.range.end.col
                elif d.range.end.line < c.v_start_line:
                    e_line = s_line
                    e_col = d.range.start.col
                else:
                    e_line = c.line_count - UInt32(1)
                    e_col = c.last_line_utf16_len
                if e_line < s_line:
                    e_line = s_line
                    e_col = d.range.start.col
                elif e_line == s_line and e_col < d.range.start.col:
                    e_col = d.range.start.col
                var mapped = d.copy()
                mapped.range = LspRange(
                    LspPosition(s_line, d.range.start.col),
                    LspPosition(e_line, e_col),
                )
                out[ci][2].append(mapped^)
                placed = True
                break
        if not placed and len(out) > 0:
            var last_idx = len(out) - 1
            ref lc = cells[last_idx]
            var clamp_line = lc.line_count - UInt32(
                1
            ) if lc.line_count > UInt32(0) else UInt32(0)
            var mapped = d.copy()
            mapped.range = LspRange(
                LspPosition(clamp_line, UInt32(0)),
                LspPosition(clamp_line, UInt32(0)),
            )
            out[last_idx][2].append(mapped^)
    return out^
