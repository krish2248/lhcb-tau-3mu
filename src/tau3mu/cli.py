"""Command line interface: ``uv run tau3mu <command>``."""

import argparse
import sys

from tau3mu import data


def run_data() -> None:
    """Download the files if needed, cache them and print a summary of each."""
    tables = list(data.REQUIRED_COLUMNS)
    csv_files_exist = [(data.RAW_DIR / f"{name}.csv").exists() for name in tables]
    if not all(csv_files_exist):
        data.download()
    for name in tables:
        print(data.describe(name, data.load(name)))


def main() -> None:
    """Parse the command line and run the chosen command."""
    parser = argparse.ArgumentParser(prog="tau3mu", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data", help="download and cache the competition data")
    arguments = parser.parse_args()

    try:
        if arguments.command == "data":
            run_data()
    except (RuntimeError, FileNotFoundError) as error:
        sys.exit(str(error))
