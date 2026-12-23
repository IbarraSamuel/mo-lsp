"""Executable entrypoint for `bin/mo-check-v4`."""

from std.sys import exit
from mo_v4.cli.main import run_cli


def main() raises:
    var code = run_cli()
    if code != 0:
        exit(code)
