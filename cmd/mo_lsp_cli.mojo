"""Executable entrypoint for bin/mo-lsp (stdio JSON-RPC 2.0 LSP server)."""

from std.sys import exit
from mo_check.lsp.server import run_lsp_cli


def main() raises:
    var code = run_lsp_cli()
    if code != 0:
        exit(code)
