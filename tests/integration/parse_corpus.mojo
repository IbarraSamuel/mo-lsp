"""Compiled integration runner that lexes and parses a list of Mojo source files."""

from std.collections import List
from std.os import abort
from std.sys import argv, stderr
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.ids import FileId
from mo_check.ir.interner import StringInterner
from mo_check.syntax.lexer import lex_source
from mo_check.syntax.parser import parse_tokens
from mo_check.syntax.tokens import TokenKind


def _compute_line_col(source: String, byte_offset: UInt32) -> Tuple[Int, Int]:
    var target = Int(byte_offset)
    var bytes = source.as_bytes()
    var n = len(bytes)
    if target > n:
        target = n
    var line = 1
    var line_start = 0
    for i in range(target):
        if bytes[i] == UInt8(ord("\n")):
            line += 1
            line_start = i + 1
    return (line, target - line_start + 1)


def _read_path_list(list_path: String) raises -> List[String]:
    var raw: String
    with open(list_path, "r") as fh:
        raw = fh.read()
    var paths = List[String]()
    var lines = raw.split("\n")
    for i in range(len(lines)):
        var trimmed = String(lines[i].strip())
        if trimmed.byte_length() > 0:
            paths.append(trimmed^)
    return paths^


def main() raises:
    var raw_args = argv()
    var paths = List[String]()
    var i = 1
    while i < len(raw_args):
        var arg = String(raw_args[i])
        if arg == "--list":
            if i + 1 >= len(raw_args):
                print("error: --list requires a file argument", file=stderr)
                abort("missing --list argument")
            var list_paths = _read_path_list(String(raw_args[i + 1]))
            for j in range(len(list_paths)):
                paths.append(list_paths[j])
            i += 2
            continue
        paths.append(arg)
        i += 1

    if len(paths) == 0:
        print("error: no input files provided", file=stderr)
        abort("no input files")

    var total_files = len(paths)
    var total_tokens = 0
    var total_ast_nodes = 0
    var failed_files = 0

    for idx in range(total_files):
        var path = paths[idx]
        var source: String
        with open(path, "r") as fh:
            source = fh.read()

        var fid = FileId(UInt32(idx))
        var interner = StringInterner()
        var diag = DiagnosticEngine()

        var stream = lex_source(fid, source, interner, diag)
        var tok_count = len(stream.tokens)
        total_tokens += tok_count

        var eof_ok = (
            tok_count > 0 and stream.tokens[tok_count - 1].kind == TokenKind.eof
        )
        var has_real_tokens = tok_count > 1

        var arena = parse_tokens(stream^, source, interner, diag)
        var node_count = arena.total_nodes()
        total_ast_nodes += node_count

        var err_count = diag.committed_error_count()
        var trivial_fail = has_real_tokens and node_count == 0
        if err_count > 0 or arena.has_errors or not eof_ok or trivial_fail:
            failed_files += 1
            print(
                "FAIL",
                path,
                "errors=",
                err_count,
                "eof_ok=",
                eof_ok,
                "nodes=",
                node_count,
                file=stderr,
            )
            var indices = diag.deduplicated_committed_indices()
            for d in range(len(indices)):
                ref rec = diag.records[Int(indices[d])]
                var lc = _compute_line_col(source, rec.span.start_byte)
                print(
                    "  ",
                    path,
                    ":",
                    lc[0],
                    ":",
                    lc[1],
                    ": ",
                    rec.code,
                    ": ",
                    rec.message,
                    sep="",
                    file=stderr,
                )

    print(
        "Corpus parse summary: files=",
        total_files,
        " failed=",
        failed_files,
        " tokens=",
        total_tokens,
        " ast_nodes=",
        total_ast_nodes,
        sep="",
    )
    if failed_files > 0:
        raise Error("corpus parse failed")
