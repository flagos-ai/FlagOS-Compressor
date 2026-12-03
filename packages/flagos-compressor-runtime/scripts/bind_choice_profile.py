"""Attach contemporaneous serving evidence to a completed legacy choice report.

Creates a separate binding; never modifies input reports or score journals.
All dataset questions and all original raw score records must be present.
"""

import argparse
import json

from flagos_compressor_runtime.profile_binding import create_choice_profile_binding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "metadata", "observation", "journal", "dataset", "output"):
        parser.add_argument("--" + name, required=True)
    print(json.dumps(create_choice_profile_binding(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
