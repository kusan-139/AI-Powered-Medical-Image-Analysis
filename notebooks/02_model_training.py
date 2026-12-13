"""Print the saved training history for a project model."""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from training.trainer import run_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["pneumonia", "skin", "brain", "oct"], default="pneumonia")
    args = parser.parse_args()
    path = run_directory(args.task) / "history.json"
    if not path.is_file():
        parser.exit(1, f"Train {args.task} first with main.py --mode train.\n")
    history = json.loads(path.read_text(encoding="utf-8"))
    for entry in history:
        train, val, loss = (entry[key] for key in ("train_metric", "val_metric", "val_loss"))
        if not all(map(math.isfinite, (train, val, loss))):
            parser.exit(1, "Training history contains non-finite values.\n")
        print(f"Epoch {entry['epoch']}: training {train:.4f}, validation {val:.4f}, validation loss {loss:.4f}")
    print(path)


if __name__ == "__main__":
    main()
