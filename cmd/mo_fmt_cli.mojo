"""Executable entrypoint for bin/mo-fmt."""

from std.sys import exit
from mo_v4.fmt.cli import run_fmt_cli


def main() raises:
    var code = run_fmt_cli()
    if code != 0:
        exit(code)
