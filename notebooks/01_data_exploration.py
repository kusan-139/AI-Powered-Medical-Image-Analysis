"""Inspect the real dataset splits using the project loaders."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data.data_loader import load_brain_mri, load_chest_xray, load_ham10000, load_oct


def main():
    loaders = {"pneumonia": load_chest_xray, "skin": load_ham10000, "brain": load_brain_mri, "oct": load_oct}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[*loaders, "all"], default="all")
    args = parser.parse_args()
    for task in loaders if args.task == "all" else [args.task]:
        loaders[task]()


if __name__ == "__main__":
    main()
