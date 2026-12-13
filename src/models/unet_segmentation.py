"""
src/models/unet_segmentation.py
──────────────────────────────────────────────────────────
U-Net segmentation model using segmentation_models_pytorch.

Architecture:
  • Encoder: ResNet34 (pretrained on ImageNet)
  • Decoder: U-Net with skip connections
  • Output: 1-channel sigmoid mask (binary segmentation)

Loss: Combined Dice + BCE loss for robust training.
──────────────────────────────────────────────────────────
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import segmentation_models_pytorch as smp
    SMP_AVAILABLE = True
except ImportError:
    SMP_AVAILABLE = False


class BrainSegmentationModel(nn.Module):
    """
    U-Net for brain tumor segmentation.

    Uses segmentation_models_pytorch for a pretrained encoder
    with proper skip connections and decoder.
    """

    def __init__(
        self,
        encoder_name: str = "resnet34",
        num_classes: int = 1,
        pretrained: bool = True,
        in_channels: int = 3,
    ):
        super().__init__()

        self.encoder_name = encoder_name
        self.num_classes = num_classes

        if not SMP_AVAILABLE:
            raise ImportError(
                "segmentation-models-pytorch is required. "
                "Install with: pip install segmentation-models-pytorch"
            )

        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet" if pretrained else None,
            in_channels=in_channels,
            classes=num_classes,
            activation=None,  # We apply sigmoid in loss/inference
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, 3, H, W).

        Returns
        -------
        torch.Tensor
            Raw logits of shape (B, 1, H, W) for binary segmentation.
        """
        return self.model(x)

    def predict_mask(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Predict binary mask.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, 3, H, W).
        threshold : float
            Binarization threshold.

        Returns
        -------
        torch.Tensor
            Binary mask of shape (B, 1, H, W).
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)
            return (probs > threshold).float()

    def get_last_conv_layer(self) -> nn.Module:
        """Return the last conv layer of the decoder (for Grad-CAM)."""
        for name, module in reversed(list(self.model.decoder.named_modules())):
            if isinstance(module, nn.Conv2d):
                return module
        return None

    def summary(self):
        """Print model summary."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"\n  Model: BrainSegmentation (U-Net + {self.encoder_name})")
        print(f"  Task: Binary segmentation")
        print(f"  Total params:     {total:>12,}")
        print(f"  Trainable params: {trainable:>12,}")
        print()


# ══════════════════════════════════════════════════════════
#  LOSS FUNCTIONS
# ══════════════════════════════════════════════════════════

class DiceBCELoss(nn.Module):
    """
    Combined Dice + Binary Cross-Entropy loss.

    This combination works well for medical segmentation:
    - Dice handles class imbalance (tumor is usually small)
    - BCE provides pixel-level supervision stability
    """

    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits : torch.Tensor
            Raw model output (B, 1, H, W).
        targets : torch.Tensor
            Ground truth binary mask (B, 1, H, W).
        """
        probs = torch.sigmoid(logits.float())
        dims = tuple(range(1, logits.ndim))
        positive = targets.sum(dims) > 0
        dice_loss = 1 - (2 * (probs * targets).sum(dims) + self.smooth) / (probs.sum(dims) + targets.sum(dims) + self.smooth)
        dice_loss = torch.where(positive, dice_loss, torch.zeros_like(dice_loss))
        bce_loss = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction='none').mean(dims)
        return (self.dice_weight * dice_loss + self.bce_weight * bce_loss).mean()



class DiceLoss(nn.Module):
    """Standalone Dice loss for segmentation."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        intersection = (probs_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (
            probs_flat.sum() + targets_flat.sum() + self.smooth
        )
        return 1.0 - dice


class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class classification with class imbalance.

    Reduces the loss for well-classified examples, focusing on hard ones.
    Particularly useful for HAM10000 with severe class imbalance.

    Reference: Lin et al., "Focal Loss for Dense Object Detection", 2017
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits : (B, C) raw logits
        targets : (B,) integer class labels
        """
        ce_loss = F.cross_entropy(
            logits, targets,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.alpha is not None:
            focal_loss = self.alpha[targets] * focal_loss
        return focal_loss.mean()


# ══════════════════════════════════════════════════════════
#  SEGMENTATION METRICS (differentiable, for training)
# ══════════════════════════════════════════════════════════

def dice_coefficient(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1.0,
) -> float:
    """
    Compute Dice coefficient for evaluation.

    Parameters
    ----------
    logits : (B, 1, H, W) raw model output
    targets : (B, 1, H, W) binary mask
    threshold : float for binarization
    smooth : smoothing factor

    Returns
    -------
    float — Dice score in [0, 1]
    """
    with torch.no_grad():
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()
        preds_flat = preds.view(-1)
        targets_flat = targets.view(-1)
        intersection = (preds_flat * targets_flat).sum()
        dice = (2.0 * intersection + smooth) / (
            preds_flat.sum() + targets_flat.sum() + smooth
        )
        return dice.item()


def iou_score(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1.0,
) -> float:
    """
    Compute Intersection over Union (IoU / Jaccard index).

    Parameters
    ----------
    logits : (B, 1, H, W) raw model output
    targets : (B, 1, H, W) binary mask

    Returns
    -------
    float — IoU in [0, 1]
    """
    with torch.no_grad():
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()
        preds_flat = preds.view(-1)
        targets_flat = targets.view(-1)
        intersection = (preds_flat * targets_flat).sum()
        union = preds_flat.sum() + targets_flat.sum() - intersection
        iou = (intersection + smooth) / (union + smooth)
        return iou.item()


def build_segmentation_model(
    config: dict = None,
) -> BrainSegmentationModel:
    """
    Build a segmentation model for brain MRI.

    Parameters
    ----------
    config : dict or None
        Task configuration from config.yaml

    Returns
    -------
    BrainSegmentationModel
    """
    encoder = "resnet34"
    if config:
        encoder = config.get("backbone", encoder)

    model = BrainSegmentationModel(
        encoder_name=encoder,
        num_classes=1,
        pretrained=(config or {}).get("pretrained", True),
    )

    model.summary()
    return model
