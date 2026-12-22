"""Command line interface: ``uv run tau3mu <command>``."""

import argparse
import sys

from tau3mu import pipeline

STEPS = {
    "data": pipeline.run_data,
    "cv": pipeline.run_cv,
    "fit": pipeline.run_fit,
    "checks": pipeline.run_checks,
    "explain": pipeline.run_explain,
    "site": pipeline.run_site,
    "report": pipeline.run_report,
}


def main() -> None:
    """Parse the command line and run one step, or all of them in order."""
    parser = argparse.ArgumentParser(prog="tau3mu", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, step in STEPS.items():
        commands.add_parser(name, help=step.__doc__)
    commands.add_parser("all", help="Run all steps in this order.")
    arguments = parser.parse_args()

    chosen = list(STEPS) if arguments.command == "all" else [arguments.command]
    try:
        for name in chosen:
            print(f"== {name}", flush=True)
            STEPS[name]()
    except (RuntimeError, FileNotFoundError) as error:
        sys.exit(str(error))
