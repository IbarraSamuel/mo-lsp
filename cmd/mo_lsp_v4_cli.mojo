"""Executable entrypoint for `bin/mo-lsp-v4` (concurrent stdio JSON-RPC 2.0 LSP server)."""

from std.sys import exit

from mo_v4.lsp.server import run_lsp_v4_cli


def main() raises:
    var code = run_lsp_v4_cli()
    if code != 0:
        exit(code)
