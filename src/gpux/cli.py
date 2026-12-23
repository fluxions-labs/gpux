"""The gpux command."""

from __future__ import annotations

import argparse
import sys

from . import __version__, setup
from .store import Store


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpux", description="Run Python scripts on your own Colab and Kaggle GPUs.")
    parser.add_argument("--version", action="version", version=f"gpux {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    commands.add_parser("setup", help="check sign-ins and fix what is missing")
    commands.add_parser("quota", help="show how much GPU time is left")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    store = Store()
    if args.command == "setup":
        return setup.setup(store)
    return setup.quota(store)


if __name__ == "__main__":
    sys.exit(main())
