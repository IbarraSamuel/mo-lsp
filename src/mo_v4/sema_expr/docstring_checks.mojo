"""Docstring presence, summary, section, and parameter/argument validation.

Layer: `mo_v4.sema_expr`. Gated behind `LintConfig.wants_docstrings()`
(`--diagnose-missing-doc-strings`). Always emits warnings (promoted to errors
only under `-Werror`).

# upstream: Mojo/lib/MojoParser/DocString.cpp:47-50,74-183,238-243,495-521,572-752,795-991
"""

from std.collections import Dict, List, Optional

from mo_v4.base import DiagNote, FileLineIndex, TextSpan

from mo_v4.sema_expr.lint import LintConfig
from mo_v4.sema_expr.typed_body import TypedBody


struct DocParamSpec(Copyable, Movable):
    """Parameter or argument descriptor passed to `DocStringValidator`."""

    var name: String
    var is_inferred: Bool
    var is_self: Bool

    def __init__(
        out self,
        name: String,
        is_inferred: Bool = False,
        is_self: Bool = False,
    ):
        self.name = name
        self.is_inferred = is_inferred
        self.is_self = is_self


struct _DocLine(Copyable, Movable):
    var abs_start: UInt32
    var abs_end: UInt32
    var indent: Int
    var text: String
    var is_blank: Bool

    def __init__(
        out self,
        abs_start: UInt32,
        abs_end: UInt32,
        indent: Int,
        text: String,
        is_blank: Bool,
    ):
        self.abs_start = abs_start
        self.abs_end = abs_end
        self.indent = indent
        self.text = text
        self.is_blank = is_blank


# upstream: Mojo/lib/MojoParser/DocString.cpp:47-50 (isPrivateMemberName)
def is_private_member_name(name: String) -> Bool:
    """Return True if `name` starts with `_` and is not a dunder (`__*__`)."""
    var n = name.byte_length()
    if n == 0:
        return False
    var bs = name.as_bytes()
    if bs[0] != UInt8(ord("_")):
        return False
    if n >= 4 and bs[1] == UInt8(ord("_")) and bs[n - 1] == UInt8(ord("_")) and bs[n - 2] == UInt8(ord("_")):
        return False
    return True


def _module_stem_from_path(file_path: String) -> String:
    var bs = file_path.as_bytes()
    var n = len(bs)
    var slash = -1
    for i in range(n):
        if bs[i] == UInt8(ord("/")):
            slash = i
    var base = String(file_path[byte = slash + 1 : n])
    if base.endswith(".mojo"):
        return String(base[byte = 0 : base.byte_length() - 5])
    if base.endswith(".🔥"):
        return String(base[byte = 0 : base.byte_length() - 4])
    return base^


# upstream: Mojo/lib/MojoParser/DocString.cpp:163-183 (FileModuleOp / isOpInPrivateModule)
def is_private_module_path(file_path: String) -> Bool:
    """Return True if the module file (or an enclosing package) is private (starts with `_`, not `__init__`)."""
    var stem = _module_stem_from_path(file_path)
    if stem.byte_length() == 0:
        return True
    if stem != "__init__" and stem.startswith("_"):
        return True
    return False


def _is_mangled_autoparam(name: String) -> Bool:
    return "`" in name or name == "__result__"


def _is_valid_style_first(b: UInt8) -> Bool:
    return not (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))


def _is_valid_style_last(b: UInt8) -> Bool:
    return (
        b == UInt8(ord("."))
        or b == UInt8(ord("!"))
        or b == UInt8(ord("?"))
        or b == UInt8(ord("`"))
    )


def _trim_range(s: String, lo: Int, hi: Int) -> Tuple[Int, Int]:
    var bs = s.as_bytes()
    var a = lo
    var b = hi
    while a < b and (bs[a] == UInt8(ord(" ")) or bs[a] == UInt8(ord("\t"))):
        a += 1
    while b > a and (bs[b - 1] == UInt8(ord(" ")) or bs[b - 1] == UInt8(ord("\t"))):
        b -= 1
    return (a, b)


def _quote_prefix_len(raw: String) -> Int:
    var bs = raw.as_bytes()
    var n = len(bs)
    if n >= 6:
        if (
            (bs[0] == UInt8(ord('"')) and bs[1] == UInt8(ord('"')) and bs[2] == UInt8(ord('"')))
            or (bs[0] == UInt8(ord("'")) and bs[1] == UInt8(ord("'")) and bs[2] == UInt8(ord("'")))
        ):
            return 3
    if n >= 2 and (bs[0] == UInt8(ord('"')) or bs[0] == UInt8(ord("'"))):
        return 1
    return 0


def _split_doc_lines(
    raw_literal: String, abs_start: UInt32
) -> List[_DocLine]:
    var qlen = _quote_prefix_len(raw_literal)
    var n = raw_literal.byte_length()
    var body_s = qlen
    var body_e = n - qlen if n >= 2 * qlen else n
    var bs = raw_literal.as_bytes()
    var lines = List[_DocLine]()
    var pos = body_s
    while pos <= body_e:
        var ls = pos
        while pos < body_e and bs[pos] != UInt8(ord("\n")) and bs[pos] != UInt8(ord("\r")):
            pos += 1
        var le = pos
        var next_pos = pos
        if next_pos < body_e and bs[next_pos] == UInt8(ord("\r")):
            next_pos += 1
        if next_pos < body_e and bs[next_pos] == UInt8(ord("\n")):
            next_pos += 1
        var ind = 0
        var ts = ls
        while ts < le and (bs[ts] == UInt8(ord(" ")) or bs[ts] == UInt8(ord("\t"))):
            ind += 1 if bs[ts] == UInt8(ord(" ")) else 4
            ts += 1
        var te = le
        while te > ts and (bs[te - 1] == UInt8(ord(" ")) or bs[te - 1] == UInt8(ord("\t"))):
            te -= 1
        var is_blank = ts >= te
        var txt = String("") if is_blank else String(raw_literal[byte=ts:te])
        lines.append(
            _DocLine(
                abs_start + UInt32(ts),
                abs_start + UInt32(te if not is_blank else ls),
                ind,
                txt,
                is_blank,
            )
        )
        if next_pos == pos:
            break
        pos = next_pos
    return lines^


def _is_known_section_tag(text: String) -> String:
    if text == "Constraints:":
        return String("Constraints")
    if text == "Args:":
        return String("Args")
    if text == "Parameters:":
        return String("Parameters")
    if text == "Returns:":
        return String("Returns")
    if text == "Raises:":
        return String("Raises")
    return String("")


def _parse_entry_line(text: String) -> Tuple[Bool, String, String]:
    """Parse `name: description` inside `Args:` or `Parameters:`."""
    var bs = text.as_bytes()
    var n = len(bs)
    if n == 0:
        return (False, String(""), String(""))
    var colon = -1
    for i in range(n):
        if bs[i] == UInt8(ord(":")):
            colon = i
            break
    if colon <= 0:
        return (False, String(""), String(""))
    var lhs_t = _trim_range(text, 0, colon)
    var name = String(text[byte = lhs_t[0] : lhs_t[1]])
    # Reject lines with spaces in the name (prose with a colon).
    var nbs = name.as_bytes()
    if len(nbs) == 0:
        return (False, String(""), String(""))
    for i in range(len(nbs)):
        var c = nbs[i]
        var ok = (
            (c >= UInt8(ord("a")) and c <= UInt8(ord("z")))
            or (c >= UInt8(ord("A")) and c <= UInt8(ord("Z")))
            or (c >= UInt8(ord("0")) and c <= UInt8(ord("9")))
            or c == UInt8(ord("_"))
            or c == UInt8(ord("*"))
        )
        if not ok:
            return (False, String(""), String(""))
    var rhs_t = _trim_range(text, colon + 1, n)
    var desc = String("") if rhs_t[0] >= rhs_t[1] else String(text[byte = rhs_t[0] : rhs_t[1]])
    return (True, name^, desc^)


# upstream: Mojo/lib/MojoParser/DocString.cpp:572-583 (validateStyle)
def _validate_style(
    text: String,
    subject_label: String,
    abs_start: UInt32,
    abs_end: UInt32,
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    var bs = text.as_bytes()
    var n = len(bs)
    if n == 0:
        return
    if not _is_valid_style_first(bs[0]):
        var ch_s = String(text[byte=0:1])
        _ = body.emit_warning(
            String("W_DOCSTRING_STYLE"),
            String(
                t"{subject_label} should begin with a capital letter or non-alpha character, but this begins with '{ch_s}'"
            ),
            abs_start,
            abs_end,
            line_index,
        )
    if not _is_valid_style_last(bs[n - 1]):
        var ch_e = String(text[byte = n - 1 : n])
        _ = body.emit_warning(
            String("W_DOCSTRING_STYLE"),
            String(
                t"{subject_label} should end with a period '.', exclamation mark '!', question mark '?', or backtick '`', but this ends with '{ch_e}'"
            ),
            abs_start,
            abs_end,
            line_index,
        )


# upstream: Mojo/lib/MojoParser/DocString.cpp:495-521 (diagnoseMissingDocStrings)
def check_module_docstring(
    file_path: String,
    has_doc: Bool,
    raw_literal: String,
    abs_start: UInt32,
    abs_end: UInt32,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    """Validate module-level docstring at line 1 col 1 (skipping private `_*.mojo` except `__init__`)."""
    if not config.enable_lints or not config.wants_docstrings():
        return
    if is_private_module_path(file_path):
        return
    var mod_name = _module_stem_from_path(file_path)
    if not has_doc:
        _ = body.emit_warning(
            String("W_DOCSTRING_MISSING"),
            String(t"public module '{mod_name}' is missing a doc string"),
            UInt32(0),
            UInt32(0),
            line_index,
        )
        return
    var empty_p = List[DocParamSpec]()
    var empty_a = List[DocParamSpec]()
    validate_decl_docstring(
        mod_name,
        String("module"),
        False,
        False,
        True,
        raw_literal,
        abs_start,
        abs_end,
        UInt32(0),
        UInt32(0),
        empty_p,
        empty_a,
        False,
        False,
        False,
        line_index,
        config,
        body,
    )


# upstream: Mojo/lib/MojoParser/DocString.cpp:595-991 (DocStringValidator)
def validate_decl_docstring(
    decl_name: String,
    decl_kind: String,
    has_doc_hidden: Bool,
    is_parent_private: Bool,
    has_doc: Bool,
    raw_literal: String,
    doc_abs_start: UInt32,
    doc_abs_end: UInt32,
    decl_abs_start: UInt32,
    decl_abs_end: UInt32,
    params: List[DocParamSpec],
    args: List[DocParamSpec],
    has_results: Bool,
    has_out_self_result: Bool,
    can_raise: Bool,
    line_index: FileLineIndex,
    config: LintConfig,
    mut body: TypedBody,
):
    """Validate docstring presence, summary, sections, and arg/param entries for a declaration."""
    if not config.enable_lints or not config.wants_docstrings():
        return
    if has_doc_hidden or is_parent_private:
        return
    var is_private = is_private_member_name(decl_name)
    if not has_doc:
        if not is_private and config.diagnose_missing_doc_strings:
            _ = body.emit_warning(
                String("W_DOCSTRING_MISSING"),
                String(t"public symbol '{decl_name}' is missing a doc string"),
                decl_abs_start,
                decl_abs_end,
                line_index,
            )
        return

    var lines = _split_doc_lines(raw_literal, doc_abs_start)
    if len(lines) == 0:
        return
    var q_pos = line_index.line_col(doc_abs_start)
    var base_indent = Int(q_pos[1]) - 1 if q_pos[1] > UInt32(0) else 0

    # Summary sentence: join wrapped lines up to first blank line or section tag.
    var idx = 0
    while idx < len(lines) and lines[idx].is_blank:
        idx += 1
    var summary = String("")
    var summary_start = doc_abs_start
    var summary_end = doc_abs_end
    var summary_started = False
    while idx < len(lines):
        if lines[idx].is_blank:
            break
        if _is_known_section_tag(lines[idx].text).byte_length() > 0:
            break
        if not summary_started:
            summary_start = lines[idx].abs_start
            summary_started = True
        else:
            summary += " "
        summary += lines[idx].text
        summary_end = lines[idx].abs_end
        idx += 1
    if summary_started and summary.byte_length() > 0:
        _validate_style(
            summary,
            String("doc string summary"),
            summary_start,
            summary_end,
            line_index,
            body,
        )

    # Traits skip section validation (upstream TODO #21850).
    if decl_kind == "trait" or decl_kind == "field":
        return

    var seen_sections = Dict[String, Tuple[UInt32, UInt32]]()
    var section_idx = idx
    while section_idx < len(lines):
        if lines[section_idx].is_blank:
            section_idx += 1
            continue
        var sec_name = _is_known_section_tag(lines[section_idx].text)
        if sec_name.byte_length() == 0:
            section_idx += 1
            continue
        var sec_line_s = lines[section_idx].abs_start
        var sec_line_e = lines[section_idx].abs_end
        var sec_indent = lines[section_idx].indent
        if sec_indent > base_indent:
            _ = body.emit_warning(
                String("W_DOCSTRING_SECTION"),
                String(t"section tag '{sec_name}' is overindented"),
                sec_line_s,
                sec_line_e,
                line_index,
            )
        var is_dup_section = False
        if case .some(prev_span) = seen_sections.find(sec_name):
            is_dup_section = True
            var ppos = line_index.line_col(prev_span[0])
            var notes = List[DiagNote]()
            notes.append(
                DiagNote(
                    String("see previous definition here"),
                    TextSpan(
                        body.file_path,
                        prev_span[0],
                        prev_span[1],
                        ppos[0],
                        ppos[1],
                    ),
                )
            )
            _ = body.emit_warning(
                String("W_DOCSTRING_SECTION"),
                String(t"duplicate '{sec_name}' section found in doc string"),
                sec_line_s,
                sec_line_e,
                line_index,
                notes,
            )
        else:
            seen_sections[sec_name] = (sec_line_s, sec_line_e)

        if not is_dup_section and decl_kind == "fn":
            if sec_name == "Returns" and not has_results:
                _ = body.emit_warning(
                    String("W_DOCSTRING_SECTION"),
                    String("unexpected 'Returns' in doc string for function with no results"),
                    sec_line_s,
                    sec_line_e,
                    line_index,
                )
            elif sec_name == "Raises" and not can_raise:
                _ = body.emit_warning(
                    String("W_DOCSTRING_SECTION"),
                    String("unexpected 'Raises' in doc string for function that does not throw"),
                    sec_line_s,
                    sec_line_e,
                    line_index,
                )

        # Collect body lines belonging to this section until next section tag at <= sec_indent.
        var body_start = section_idx + 1
        var body_end = body_start
        var has_content = False
        while body_end < len(lines):
            if lines[body_end].is_blank:
                body_end += 1
                continue
            var maybe_sec = _is_known_section_tag(lines[body_end].text)
            if maybe_sec.byte_length() > 0:
                break
            if lines[body_end].indent <= sec_indent and lines[body_end].indent <= base_indent:
                break
            has_content = True
            body_end += 1

        if not has_content:
            _ = body.emit_warning(
                String("W_DOCSTRING_SECTION"),
                String(t"'{sec_name}' section is empty"),
                sec_line_s,
                sec_line_e,
                line_index,
            )
        elif not is_dup_section:
            if sec_name == "Args" or sec_name == "Parameters":
                var is_params = sec_name == "Parameters"
                var noun = String("parameter") if is_params else String("argument")
                var decl_list = params.copy() if is_params else args.copy()
                _validate_param_or_arg_section(
                    lines,
                    body_start,
                    body_end,
                    sec_indent,
                    sec_line_s,
                    sec_line_e,
                    noun,
                    decl_list,
                    line_index,
                    body,
                )
            else:
                var sec_body = String("")
                var sb_start = sec_line_s
                var sb_end = sec_line_e
                var sb_started = False
                for bi in range(body_start, body_end):
                    if lines[bi].is_blank:
                        if sb_started:
                            break
                        continue
                    if not sb_started:
                        sb_start = lines[bi].abs_start
                        sb_started = True
                    else:
                        sec_body += " "
                    sec_body += lines[bi].text
                    sb_end = lines[bi].abs_end
                if sb_started and sec_body.byte_length() > 0:
                    _validate_style(
                        sec_body,
                        String("section body"),
                        sb_start,
                        sb_end,
                        line_index,
                        body,
                    )
        section_idx = body_end

    # Missing required sections on public symbols.
    if is_private or not config.diagnose_missing_doc_strings:
        return
    var has_req_params = False
    for i in range(len(params)):
        if not params[i].is_inferred and not _is_mangled_autoparam(params[i].name):
            has_req_params = True
            break
    var has_req_args = False
    for i in range(len(args)):
        if not args[i].is_self and not _is_mangled_autoparam(args[i].name):
            has_req_args = True
            break
    if decl_kind == "fn":
        if has_req_params and "Parameters" not in seen_sections:
            _ = body.emit_warning(
                String("W_DOCSTRING_SECTION"),
                String("function takes parameters, but has no 'Parameters' in doc string"),
                decl_abs_start,
                decl_abs_end,
                line_index,
            )
        if has_req_args and "Args" not in seen_sections:
            _ = body.emit_warning(
                String("W_DOCSTRING_SECTION"),
                String("function takes arguments, but has no 'Args' in doc string"),
                decl_abs_start,
                decl_abs_end,
                line_index,
            )
        if has_results and not has_out_self_result and "Returns" not in seen_sections:
            _ = body.emit_warning(
                String("W_DOCSTRING_SECTION"),
                String("function has results, but has no 'Returns' in doc string"),
                decl_abs_start,
                decl_abs_end,
                line_index,
            )
        if can_raise and "Raises" not in seen_sections:
            _ = body.emit_warning(
                String("W_DOCSTRING_SECTION"),
                String("function can throw errors, but has no 'Raises' in doc string"),
                decl_abs_start,
                decl_abs_end,
                line_index,
            )
    elif decl_kind == "struct":
        if has_req_params and "Parameters" not in seen_sections:
            _ = body.emit_warning(
                String("W_DOCSTRING_SECTION"),
                String("struct takes parameters, but has no 'Parameters' in doc string"),
                decl_abs_start,
                decl_abs_end,
                line_index,
            )
    elif decl_kind == "alias":
        if has_req_params and "Parameters" not in seen_sections:
            _ = body.emit_warning(
                String("W_DOCSTRING_SECTION"),
                String("comptime value has parameters, but has no 'Parameters' in doc string"),
                decl_abs_start,
                decl_abs_end,
                line_index,
            )


# upstream: Mojo/lib/MojoParser/DocString.cpp:595-690 (processParamOrArgs)
def _validate_param_or_arg_section(
    lines: List[_DocLine],
    body_start: Int,
    body_end: Int,
    sec_indent: Int,
    sec_line_s: UInt32,
    sec_line_e: UInt32,
    noun: String,
    decl_list: List[DocParamSpec],
    line_index: FileLineIndex,
    mut body: TypedBody,
):
    var decl_idx_map = Dict[String, Int]()
    var required_names = List[String]()
    for i in range(len(decl_list)):
        ref p = decl_list[i]
        if _is_mangled_autoparam(p.name):
            continue
        decl_idx_map[p.name] = i
        if not p.is_inferred and not p.is_self:
            required_names.append(p.name)

    var entry_indent = -1
    var seen_entries = Dict[String, Tuple[UInt32, UInt32]]()
    var doc_pos_idx = 0
    var emitted_order = False
    var i = body_start
    while i < body_end:
        if lines[i].is_blank:
            i += 1
            continue
        if entry_indent < 0:
            entry_indent = lines[i].indent
        if lines[i].indent > entry_indent:
            i += 1
            continue
        var parsed = _parse_entry_line(lines[i].text)
        if not parsed[0]:
            i += 1
            continue
        var ename = parsed[1].copy()
        var edesc = parsed[2].copy()
        var eline_s = lines[i].abs_start
        var eline_e = lines[i].abs_end
        var desc_end = eline_e
        var j = i + 1
        while j < body_end:
            if lines[j].is_blank:
                break
            if lines[j].indent <= entry_indent:
                break
            if edesc.byte_length() > 0:
                edesc += " "
            edesc += lines[j].text
            desc_end = lines[j].abs_end
            j += 1

        var decl_pos_opt = decl_idx_map.find(ename)
        if not decl_pos_opt:
            _ = body.emit_warning(
                String("W_DOCSTRING_PARAM"),
                String(t"unknown {noun} '{ename}' in doc string"),
                eline_s,
                eline_e,
                line_index,
            )
        elif ename in seen_entries:
            _ = body.emit_warning(
                String("W_DOCSTRING_PARAM"),
                String(t"duplicate {noun} '{ename}' in doc string"),
                eline_s,
                eline_e,
                line_index,
            )
        else:
            seen_entries[ename] = (eline_s, eline_e)
            var defined_idx = decl_pos_opt.value()
            # Adjust expected index when earlier optional/inferred params or `self` were omitted.
            var expected_doc_idx = 0
            for k in range(defined_idx):
                ref pk = decl_list[k]
                if _is_mangled_autoparam(pk.name):
                    continue
                if pk.is_inferred or pk.is_self:
                    if pk.name in seen_entries:
                        expected_doc_idx += 1
                else:
                    expected_doc_idx += 1
            if not emitted_order and expected_doc_idx != doc_pos_idx:
                _ = body.emit_warning(
                    String("W_DOCSTRING_ORDER"),
                    String(
                        t"'{ename}' is defined at index {defined_idx}, but specified in doc string at index {doc_pos_idx}"
                    ),
                    eline_s,
                    eline_e,
                    line_index,
                )
                emitted_order = True
            doc_pos_idx += 1
            if edesc.byte_length() == 0:
                _ = body.emit_warning(
                    String("W_DOCSTRING_PARAM"),
                    String(t"'{ename}' does not have a description"),
                    eline_s,
                    eline_e,
                    line_index,
                )
            else:
                _validate_style(
                    edesc,
                    String(t"'{ename}' description"),
                    eline_s,
                    desc_end,
                    line_index,
                    body,
                )
        i = j

    for r in range(len(required_names)):
        ref rname = required_names[r]
        if rname not in seen_entries:
            _ = body.emit_warning(
                String("W_DOCSTRING_PARAM"),
                String(t"{noun} '{rname}' is not documented"),
                sec_line_s,
                sec_line_e,
                line_index,
            )
