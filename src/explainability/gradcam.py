"""
src/explainability/gradcam.py
──────────────────────────────────────────────────────────
Grad-CAM implementation for PyTorch models.

Uses pytorch-grad-cam library for robust, tested implementation.
Supports all backbone types (EfficientNet, ResNet, etc.).

Generates:
  - Heatmap overlay visualization (original + heatmap + blend)
  - Per-image Grad-CAM for test samples
  - Batch Grad-CAM for evaluation reports

Reference: Selvaraju et al. 2017 (arXiv:1610.02391)
──────────────────────────────────────────────────────────
"""

from pathlib import Path
from typing import Any, Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLT_AVAILABLE = True
except ImportError:
    PLT_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    GRADCAM_LIB_AVAILABLE = True
except ImportError:
    GRADCAM_LIB_AVAILABLE = False


GRADCAM_DIR = Path("outputs/gradcam")
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════
#  PUBLIC API
# ══════════════════════════════════════════════════════════

def generate_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    original_image: np.ndarray,
    target_class: Optional[int] = None,
    save_path: Optional[str] = None,
    task_name: str = "prediction",
) -> Optional[np.ndarray]:
    """
    Generate Grad-CAM heatmap for a single image.

    Parameters
    ----------
    model : nn.Module
        Trained PyTorch model.
    image_tensor : torch.Tensor
        Preprocessed image tensor (1, 3, H, W) or (3, H, W).
    original_image : np.ndarray
        Original image in RGB, float32 [0, 1], shape (H, W, 3).
    target_class : int or None
        Target class for Grad-CAM. If None, uses predicted class.
    save_path : str or None
        Path to save the visualization.
    task_name : str
        Name for the visualization title.

    Returns
    -------
    np.ndarray — heatmap of shape (H, W), float32 [0, 1], or None on failure.
    """
    if save_path is None:
        save_path = str(GRADCAM_DIR / f"{task_name}_gradcam.png")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    # Ensure correct tensor shape
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)

    device = next(model.parameters()).device
    image_tensor = image_tensor.to(device)

    if GRADCAM_LIB_AVAILABLE:
        heatmap = _compute_gradcam_lib(model, image_tensor, target_class)
    else:
        heatmap = _compute_gradcam_manual(model, image_tensor, target_class)

    if heatmap is not None and PLT_AVAILABLE:
        # Resize heatmap to match original image
        H, W = original_image.shape[:2]
        if CV2_AVAILABLE and heatmap.shape != (H, W):
            from preprocessing.preprocess import restore_map
            heatmap = restore_map(heatmap, original_image.shape, tuple(image_tensor.shape[-2:]))

        _save_gradcam_visualization(
            original_image, heatmap, save_path, task_name
        )

    return heatmap


def generate_batch_gradcam(
    model: nn.Module,
    images: torch.Tensor,
    original_images: List[np.ndarray],
    labels: Optional[List[int]] = None,
    class_names: Optional[List[str]] = None,
    save_dir: Optional[str] = None,
    task_name: str = "evaluation",
    n_samples: int = 8,
) -> None:
    """
    Generate Grad-CAM heatmaps for a batch of images.

    Parameters
    ----------
    model : nn.Module
        Trained PyTorch model.
    images : torch.Tensor
        Batch of preprocessed images (N, 3, H, W).
    original_images : list of np.ndarray
        Original images (H, W, 3), float32 [0, 1].
    labels : list of int or None
        True class labels.
    class_names : list of str or None
        Class name mapping.
    save_dir : str or None
        Directory to save visualizations.
    task_name : str
        Task identifier.
    n_samples : int
        Maximum number of samples to visualize.
    """
    if save_dir is None:
        save_dir = str(GRADCAM_DIR)

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    n = min(n_samples, len(images), len(original_images))

    for i in range(n):
        target_cls = labels[i] if labels is not None else None
        label_str = ""
        if labels is not None and class_names is not None and labels[i] < len(class_names):
            label_str = f"_{class_names[labels[i]]}"

        save_path = str(Path(save_dir) / f"{task_name}_sample{i}{label_str}_gradcam.png")

        generate_gradcam(
            model=model,
            image_tensor=images[i],
            original_image=original_images[i],
            target_class=target_cls,
            save_path=save_path,
            task_name=f"{task_name} — Sample {i+1}",
        )

    print(f"  🔍 Grad-CAM saved for {n} samples → {save_dir}/")


# ══════════════════════════════════════════════════════════
#  GRAD-CAM — pytorch-grad-cam library
# ══════════════════════════════════════════════════════════

def _compute_gradcam_lib(
    model: nn.Module,
    image_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Compute Grad-CAM using pytorch-grad-cam library."""
    try:
        # Find target layer
        target_layer = _find_last_conv_layer(model)
        if target_layer is None:
            return _compute_gradcam_manual(model, image_tensor, target_class)

        # Setup targets
        targets = None
        if getattr(model, "num_classes", None) == 2:
            if target_class is not None:
                sign = 1 if target_class == 1 else -1
                targets = [lambda output: sign * output[0]]
        elif target_class is not None:
            targets = [ClassifierOutputTarget(target_class)]

        # Create GradCAM
        cam = GradCAM(model=model, target_layers=[target_layer])

        # Generate heatmap
        grayscale_cam = cam(input_tensor=image_tensor.detach().requires_grad_(True), targets=targets)
        heatmap = grayscale_cam[0]  # First image in batch

        return heatmap.astype(np.float32)

    except Exception as e:
        print(f"  ⚠️  pytorch-grad-cam failed: {e}, falling back to manual")
        return _compute_gradcam_manual(model, image_tensor, target_class)


# ══════════════════════════════════════════════════════════
#  GRAD-CAM — Manual implementation (fallback)
# ══════════════════════════════════════════════════════════

def _compute_gradcam_manual(
    model: nn.Module,
    image_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Manual Grad-CAM implementation using PyTorch hooks."""
    try:
        model.eval()

        # Find target layer
        target_layer = _find_last_conv_layer(model)
        if target_layer is None:
            return None

        # Register hooks
        activations = {}
        gradients = {}

        def forward_hook(module, input, output):
            activations["value"] = output.detach()

        def backward_hook(module, grad_input, grad_output):
            gradients["value"] = grad_output[0].detach()

        fwd_handle = target_layer.register_forward_hook(forward_hook)
        bwd_handle = target_layer.register_full_backward_hook(backward_hook)

        try:
            # Forward pass
            image_tensor.requires_grad_(True)
            output = model(image_tensor)

            # Determine target
            if output.shape[1] == 1:
                # Binary classification
                target = output[:, 0]
                if target_class == 0:
                    target = -target
            else:
                if target_class is None:
                    target_class = output.argmax(dim=1).item()
                target = output[:, target_class]

            # Backward pass
            model.zero_grad()
            target.backward(retain_graph=True)

            # Compute Grad-CAM
            acts = activations["value"]    # (1, C, h, w)
            grads = gradients["value"]     # (1, C, h, w)

            weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
            cam = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, h, w)
            cam = torch.relu(cam)

            # Normalize
            cam = cam.squeeze().cpu().numpy()
            if cam.max() > 0:
                cam = cam / cam.max()

            # Resize to input size
            H, W = image_tensor.shape[2], image_tensor.shape[3]
            if CV2_AVAILABLE:
                cam = cv2.resize(cam, (W, H))

            return cam.astype(np.float32)

        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            image_tensor.requires_grad_(False)

    except Exception as e:
        print(f"  ⚠️  Manual Grad-CAM failed: {e}")
        return None


# ══════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════

def _find_last_conv_layer(model: nn.Module) -> Optional[nn.Conv2d]:
    """Find the last Conv2d layer in the model."""
    # Check if model has a get_last_conv_layer method
    if hasattr(model, "get_last_conv_layer"):
        layer = model.get_last_conv_layer()
        if layer is not None:
            return layer

    # Search through model for last Conv2d
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    return last_conv


def _save_gradcam_visualization(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    save_path: str,
    title: str = "Grad-CAM",
    alpha: float = 0.45,
):
    """Save side-by-side: original | heatmap | overlay."""
    # Ensure original is [0, 1]
    img_vis = original_image.clip(0, 1)

    # Apply colormap to heatmap
    colormap = matplotlib.colormaps["jet"]
    heat_rgb = colormap(heatmap)[:, :, :3].astype(np.float32)

    # Create overlay
    overlay = img_vis * (1 - alpha) + heat_rgb * alpha
    overlay = overlay.clip(0, 1)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    fig.patch.set_facecolor("#0F172A")

    titles = ["Original Image", "Grad-CAM Heatmap", "Overlay"]
    imgs = [img_vis, heat_rgb, overlay]

    for ax, t, im in zip(axes, titles, imgs):
        ax.set_facecolor("#1E293B")
        ax.imshow(im)
        ax.set_title(t, color="white", fontsize=13, fontweight="bold")
        ax.axis("off")

    # Color bar
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.04)
    cbar.set_label("Activation Intensity", color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")

    fig.suptitle(f"Grad-CAM Explainability — {title}",
                 color="white", fontsize=15, fontweight="bold")
    fig.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
