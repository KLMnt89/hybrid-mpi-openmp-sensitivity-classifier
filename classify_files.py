"""
Classifies the files in a folder and lists them in the order to recover them after a disaster.

    python classify_files.py path/to/folder
"""

import argparse

from real_file_loader import RealFileLoader
from src.classification import classify_file
from src.prioritization import PriorityRanker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--top", type=int, default=20, help="how many files to list")
    args = parser.parse_args()

    files = RealFileLoader().load_from_directory(args.folder, max_files=args.max_files)
    ranked = PriorityRanker().rank_files([classify_file(f) for f in files], files)
    print(f"{'Priority':>8}  {'Level':<13}File")
    for filename, priority, level, _ in ranked[:args.top]:
        print(f"{priority:>8.2f}  {level:<13}{filename}")


if __name__ == "__main__":
    main()
