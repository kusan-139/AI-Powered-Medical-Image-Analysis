"""Generate a held-out evaluation report with the project's evaluator."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluation.evaluator import run_full_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["pneumonia", "skin", "brain", "oct"], default="pneumonia")
    args = parser.parse_args()
    result = run_full_evaluation(args.task)
    if "error" in result:
        parser.exit(1, result["error"] + "\n")


if __name__ == "__main__":
    main()
