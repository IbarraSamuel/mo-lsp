"""Executable entrypoint for bin/mo-check."""

from std.sys import exit
from mo_check.cli.main import run_cli


def main() raises:
    var code = run_cli()
    if code != 0:
        exit(code)
