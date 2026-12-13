"""Run the real classification predictor and produce its Grad-CAM overlay."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inference.predictor import Predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--task", choices=["pneumonia", "skin", "oct"], default="pneumonia")
    args = parser.parse_args()
    try:
        result = Predictor(args.task).predict(args.image)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, str(error) + "\n")
    print(result["class"], result["confidence"])
    if "gradcam_path" not in result:
        parser.exit(1, "The Grad-CAM overlay was unavailable. See the project log.\n")
    print(result["gradcam_path"])


if __name__ == "__main__":
    main()
