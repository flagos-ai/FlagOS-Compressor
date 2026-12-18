"""Seal an immutable, stopped scoring segment for exact accuracy continuation."""

import argparse
import json
from pathlib import Path

from flagos_compressor_runtime.choice_journal import seal_journal


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("journal", "metadata", "dataset", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = seal_journal(
        args.journal, json.loads(args.metadata.read_text()), args.dataset, args.output
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
