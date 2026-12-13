"""
src/utils/gpu_config.py
──────────────────────────────────────────────────────────
GPU configuration and device management.
Reads settings from .env file and auto-configures PyTorch
for optimal performance on the user's GPU.

Supports: RTX 5060 / 50-series (Blackwell), 40-series (Ada),
          30-series (Ampere), and CPU fallback.
──────────────────────────────────────────────────────────
"""

import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


def load_env(env_path: Optional[str] = None) -> Dict[str, str]:
    """
    Load GPU configuration from .env file.

    Parameters
    ----------
    env_path : str or None
        Path to .env file. If None, searches project root.

    Returns
    -------
    dict with environment variable key-value pairs
    """
    if env_path is None:
        # Search from project root
        env_path = Path(__file__).parent.parent.parent / ".env"

    env_vars = {}
    env_file = Path(env_path)

    if env_file.exists():
        with open(env_file, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    env_vars[key.strip()] = value.strip()
        logger.info(f"Loaded GPU config from {env_file}")
    else:
        logger.warning(f".env file not found at {env_file} — using defaults")

    return env_vars


def setup_device() -> "torch.device":
    """
    Configure and return the optimal compute device.

    Reads from .env for GPU preferences, then auto-detects CUDA availability.
    Configures:
      - CUDA device selection
      - TF32 matmul acceleration
      - cuDNN benchmark mode
      - Memory allocation strategy

    Returns
    -------
    torch.device — the configured device
    """
    import torch

    env = load_env()

    # Read config
    gpu_device = int(env.get("GPU_DEVICE", "0"))
    gpu_vram = float(env.get("GPU_VRAM_GB", "8"))
    mixed_precision = env.get("MIXED_PRECISION", "true").lower() == "true"

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_device}")
        torch.cuda.set_device(device)

        # GPU info
        gpu_name = torch.cuda.get_device_name(device)
        vram_total = torch.cuda.get_device_properties(device).total_memory / (1024**3)

        logger.info(f"GPU detected: {gpu_name}")
        logger.info(f"VRAM: {vram_total:.1f} GB")
        logger.info(f"CUDA version: {torch.version.cuda}")
        logger.info(f"PyTorch version: {torch.__version__}")

        # Performance optimizations
        # TF32 for faster matmul on Ampere+ (RTX 30xx, 40xx, 50xx)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # cuDNN benchmark for consistent input sizes (medical images)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

        # Memory management
        # Use expandable segments for better memory utilization
        os.environ.setdefault(
            "PYTORCH_CUDA_ALLOC_CONF",
            "expandable_segments:True"
        )

        print(f"\n  🖥️  GPU: {gpu_name} ({vram_total:.1f} GB VRAM)")
        print(f"  ⚡ CUDA {torch.version.cuda} | PyTorch {torch.__version__}")
        print(f"  🔧 TF32: ON | cuDNN benchmark: ON")
        if mixed_precision:
            print(f"  🚀 Mixed precision: ENABLED")
        print()

    else:
        device = torch.device("cpu")
        logger.warning("No CUDA GPU detected — falling back to CPU")
        print("\n  ⚠️  No GPU detected — training will be slow on CPU\n")

    return device


def get_optimal_batch_size(
    task: str,
    gpu_vram_gb: Optional[float] = None,
) -> int:
    """
    Calculate optimal batch size based on available GPU VRAM and task.

    Parameters
    ----------
    task : str
        'pneumonia', 'skin', or 'brain'
    gpu_vram_gb : float or None
        GPU VRAM in GB. If None, reads from .env or auto-detects.

    Returns
    -------
    int — recommended batch size
    """
    import torch

    if gpu_vram_gb is None:
        env = load_env()
        gpu_vram_gb = float(env.get("GPU_VRAM_GB", "8"))

        # Auto-detect if CUDA available
        if torch.cuda.is_available():
            gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    # Batch size recommendations per task and VRAM
    # These are conservative to avoid OOM
    batch_sizes = {
        "pneumonia": {  # EfficientNet-B2, 224×224
            4: 8, 6: 16, 8: 32, 12: 48, 16: 64, 24: 96,
        },
        "skin": {  # EfficientNet-B1, 224×224
            4: 8, 6: 16, 8: 32, 12: 48, 16: 64, 24: 96,
        },
        "brain": {  # U-Net ResNet34, 256×256
            4: 4, 6: 8, 8: 16, 12: 24, 16: 32, 24: 48,
        },
    }

    task_sizes = batch_sizes.get(task, batch_sizes["pneumonia"])

    # Find the largest batch size that fits
    best_bs = 4  # minimum
    for vram_threshold, bs in sorted(task_sizes.items()):
        if gpu_vram_gb >= vram_threshold:
            best_bs = bs

    logger.info(f"Optimal batch size for {task} with {gpu_vram_gb:.1f}GB VRAM: {best_bs}")
    return best_bs


def get_amp_context(enabled: bool = True):
    """
    Get the appropriate automatic mixed precision context manager.

    Parameters
    ----------
    enabled : bool
        Whether to use mixed precision.

    Returns
    -------
    torch.amp.autocast context manager
    """
    import torch

    env = load_env()
    precision_type = env.get("PRECISION_TYPE", "bf16")
    mixed_precision = env.get("MIXED_PRECISION", "true").lower() == "true"

    if not enabled or not mixed_precision or not torch.cuda.is_available():
        # Return a no-op context
        return torch.amp.autocast("cuda", enabled=False)

    # Check device capability for bf16
    if precision_type == "bf16":
        capability = torch.cuda.get_device_capability()
        if capability[0] >= 8:  # Ampere+ (SM 8.0+)
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
            logger.info("GPU doesn't support bf16 — falling back to fp16")
    else:
        dtype = torch.float16

    return torch.amp.autocast("cuda", dtype=dtype)


def seed_everything(seed: int = 42):
    """
    Set all random seeds for reproducibility.

    Parameters
    ----------
    seed : int
        Random seed value.
    """
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # For full determinism (slower training)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False

    logger.info(f"All random seeds set to {seed}")


def print_gpu_memory():
    """Print current GPU memory usage."""
    import torch

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)
        total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  GPU Memory: {allocated:.2f} GB allocated / "
              f"{reserved:.2f} GB reserved / {total:.1f} GB total")
    else:
        print("  No GPU available")
