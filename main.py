# -*- coding: utf-8 -*-
"""
============================================================
AI-Powered Medical Image Analysis System
main.py - Unified CLI entry point (PyTorch + GPU)
============================================================
Author  : Kusan Chakraborty
GitHub  : https://github.com/kusan-139
Project : AI Medical Image Analysis
============================================================
"""

import argparse
import json
import sys
from pathlib import Path

# ── Make sure src/ is importable ──────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from utils.logger import get_logger
from utils.config import load_config

logger = get_logger("Main")

# ─────────────────────────────────────────────────────────
BANNER = """
+----------------------------------------------------------+
|   [AI]  AI-Powered Medical Image Analysis System  [RX]   |
|                                                          |
|  Pneumonia Detection  |  Skin Lesion Classification      |
|  Brain Tumor Segmentation  |  Retinal OCT Classification |
|                                                          |
|  Framework : PyTorch + CUDA (GPU-accelerated)            |
|  Datasets  : Chest X-rays | HAM10000 | LGG-MRI | OCT     |
+----------------------------------------------------------+
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI-Powered Medical Image Analysis System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode setup
  python main.py --mode train   --task pneumonia
  python main.py --mode train   --task skin --epochs 30
  python main.py --mode train   --task brain --epochs 40
  python main.py --mode train   --task all
  python main.py --mode predict --task pneumonia --image data/sample/xray.jpg
  python main.py --mode evaluate --task pneumonia
  python main.py --mode dashboard
        """
    )
    parser.add_argument(
        "--mode",
        choices=["prepare", "train", "calibrate", "predict", "evaluate", "dashboard", "setup"],
        default="train",
        help="Execution mode (default: train)"
    )
    parser.add_argument(
        "--task",
        choices=["pneumonia", "skin", "brain", "oct", "all"],
        default=None,
        help="Analysis task to run (default: pneumonia)"
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to input image for prediction"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="src/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Explicit operational epoch budget (not a convergence criterion)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (overrides config)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (overrides config)"
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable mixed precision training"
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train from random initialization without downloading ImageNet weights"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    parser.add_argument('--resume', help='Path to latest.pt from the same task and configuration')
    parser.add_argument('--max-minutes', type=float, help='Explicit operational budget; interruption is not convergence')
    parser.add_argument('--smoke', action='store_true', help='Two train/validation batches; never publish as a model')
    parser.add_argument('--offline', action='store_true', help='Use the selected research models for prediction or the local dashboard')
    parser.add_argument('--staged', action='store_true', help='Evaluate the staged training pipeline using its legacy publication procedure')
    args = parser.parse_args()
    if args.offline and args.mode not in ('predict','dashboard'):
        parser.error('--offline applies to prediction and dashboard modes. Evaluation already uses the selection.')
    if args.staged and args.mode != 'evaluate':
        parser.error('--staged applies to evaluate mode')
    if args.task is None:
        args.task = 'all' if args.mode == 'prepare' else 'pneumonia'
    return args


# ─────────────────────────────────────────────────────────
def run_train(args):
    """Train a model on the selected task."""
    config = load_config(args.config)

    # Apply CLI overrides
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        for task_name in config.get("tasks", {}):
            config["tasks"][task_name]["batch_size"] = args.batch_size
    if args.lr is not None:
        config.setdefault("training", {})["learning_rate"] = args.lr
    if args.no_amp:
        config.setdefault("training", {})["mixed_precision"] = False
    if args.no_pretrained:
        config.setdefault("model", {})["pretrained"] = False

    config['training'].update(resume=args.resume, max_minutes=args.max_minutes, smoke=args.smoke)
    if args.resume and args.task == 'all': raise SystemExit('Resume one task at a time')
    tasks = ["pneumonia", "skin", "brain", "oct"] if args.task == "all" else [args.task]

    for task in tasks:
        logger.info(f"{'='*60}")
        logger.info(f"  Training task: {task}")
        logger.info(f"{'='*60}")

        from training.trainer import Trainer
        trainer = Trainer(
            task=task,
            epochs=config.get("training", {}).get("epochs", 30),
            batch_size=config.get("tasks", {}).get(task, {}).get("batch_size", 32),
            learning_rate=config.get("training", {}).get("learning_rate", 3e-4),
            config=config,
        )
        trainer.run()


# ─────────────────────────────────────────────────────────
def run_predict(args):
    """Run inference on a single image."""
    if args.image is None:
        logger.error("--image path is required for predict mode")
        sys.exit(1)

    logger.info(f"Predicting on: {args.image}")
    if args.offline:
        from inference.predictor import Predictor
        try:
            predictor = Predictor(args.task, offline=True)
            result = predictor.predict(args.image, generate_gradcam=False)
            result.update(model=predictor.config['backbone'], threshold=predictor.threshold,
                          checkpoint_sha256=predictor.selection['sha256'], status='offline_only')
            print(json.dumps(result,indent=2))
        except (OSError,ValueError,RuntimeError) as error:
            raise SystemExit(str(error)) from error
        return
    from inference.predictor import Predictor
    try:
        result = Predictor(task=args.task).predict(args.image)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error

    print("\n" + "─" * 45)
    print(f"  Image      : {args.image}")
    print(f"  Task       : {args.task}")
    if "mask_path" in result:
        print(f"  Mask       : {result['mask_path']}")
        print(f"  Foreground : {result['foreground_fraction']:.2%}")
    else:
        print(f"  Class      : {result['class']}")
        print(f"  Calibrated score: {result['confidence']:.2%}")
    if "gradcam_path" in result:
        print(f"  Grad-CAM   : {result['gradcam_path']}")
    print("─" * 45 + "\n")


# ─────────────────────────────────────────────────────────
def run_evaluate(args):
    """Evaluate a trained model on the test set."""
    tasks = ["pneumonia", "skin", "brain", "oct"] if args.task == "all" else [args.task]

    failed = False
    for task in tasks:
        logger.info(f"Evaluating task: {task}")
        if not args.staged:
            sys.path.insert(0,str(ROOT/'scripts/study_v2'))
            from training_size_offline import evaluate_selected
            try:
                result = evaluate_selected(task)
            except (ValueError,OSError,RuntimeError) as error:
                raise SystemExit(str(error)) from error
            print(json.dumps(result,indent=2))
            if result['status']=='withheld' and args.task!='all':
                failed = True
            continue
        from evaluation.evaluator import run_full_evaluation
        results = run_full_evaluation(task=task)

        if "error" in results:
            print(f"  ⚠️  {results['error']}")
            failed = True
    if failed:
        raise SystemExit(1)


# ─────────────────────────────────────────────────────────
def run_dashboard(args):
    """Launch the Flask web dashboard."""
    config = load_config(args.config).get("dashboard", {})
    host = config.get("host", "127.0.0.1")
    port = config.get("port", 5000)
    from dashboard.app import create_app
    if args.offline:
        host = '127.0.0.1'
    app = create_app(offline=args.offline)
    print(f"\n  Dashboard running at http://{host}:{port}")
    print("  Press Ctrl+C to stop.\n")
    app.run(debug=False, host=host, port=port)


# ─────────────────────────────────────────────────────────
def run_setup():
    """Create all necessary folders."""
    logger.info("Setting up project ...")
    folders = [
        "data/raw/chest_xray_v2",
        "data/raw/OCT",
        "data/raw/skin_lesion",
        "data/raw/brain_mri",
        "data/processed",
        "data/sample",
        "models/saved",
        "models/checkpoints",
        "outputs/predictions",
        "outputs/gradcam",
        "outputs/reports",
        "outputs/plots",
        "logs",
    ]
    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)
        print(f"  ✓  Created: {folder}/")

    # Check data availability
    print("\n  📦 Data Status:")
    data_checks = [
        ("data/raw/chest_xray_v2/train", "Chest X-Ray v2 (Pneumonia)"),
        ("data/raw/OCT/train", "Retinal OCT"),
        ("data/raw/skin_lesion/HAM10000_metadata.csv", "HAM10000 (Skin Lesion)"),
        ("data/raw/brain_mri/data.csv", "LGG Brain MRI"),
    ]
    for path, name in data_checks:
        exists = Path(path).exists()
        status = "✅ Found" if exists else "❌ Missing"
        print(f"    {status}: {name}")

    # Check GPU
    print("\n  🖥️  GPU Status:")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"    ✅ {gpu_name} ({vram:.1f} GB VRAM)")
        else:
            print("    ⚠️  No CUDA GPU detected")
    except ImportError:
        print("    ❌ PyTorch not installed")

    print("\n  ✅  Setup complete! Next steps:")
    print("    1. Place datasets in data/raw/")
    print("    2. Edit .env with your GPU settings")
    print("    3. Run: python main.py --mode train --task pneumonia\n")


# ─────────────────────────────────────────────────────────
def main():
    print(BANNER)
    args = parse_args()

    dispatch = {
        "prepare"   : lambda args: __import__('data.manifests', fromlist=['prepare']).prepare(args.task),
        "calibrate" : lambda args: [__import__('evaluation.evaluator', fromlist=['calibrate_task']).calibrate_task(t) for t in (["pneumonia", "skin", "brain", "oct"] if args.task == "all" else [args.task])],
        "train"     : run_train,
        "predict"   : run_predict,
        "evaluate"  : run_evaluate,
        "dashboard" : run_dashboard,
        "setup"     : run_setup,
    }

    fn = dispatch[args.mode]
    if args.mode == "setup":
        fn()
    else:
        fn(args)


if __name__ == "__main__":
    main()
