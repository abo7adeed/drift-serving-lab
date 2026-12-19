"""Command line entry point."""

from __future__ import annotations

import argparse
import json

from .experiment import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="drift-serving-lab", description=__doc__)
    parser.parse_args(argv)
    print(json.dumps(run(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
