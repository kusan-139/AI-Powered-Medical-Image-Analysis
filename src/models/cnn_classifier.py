"""
src/models/cnn_classifier.py
──────────────────────────────────────────────────────────
PyTorch CNN classifier using timm pretrained backbones.

Supported backbones:
  • EfficientNet-B0/B1/B2 (best accuracy/size trade-off)
  • ResNet34/50 (classic, reliable)
  • MobileNetV2/V3 (fast, lightweight)

Architecture:
  backbone (frozen or unfrozen)
  → AdaptiveAvgPool
  → Dropout → FC(512) → ReLU → Dropout → FC(num_classes)

Training strategy:
  Phase 1: Freeze backbone, train head (fast convergence)
  Phase 2: Unfreeze top layers, fine-tune with low LR
──────────────────────────────────────────────────────────
"""

from typing import Tuple, Optional, List
import torch
import torch.nn as nn

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


class MedicalClassifier(nn.Module):
    """
    Medical image classifier built on top of a pretrained backbone.

    Parameters
    ----------
    backbone : str
        Name of the timm backbone (e.g., 'efficientnet_b2').
    num_classes : int
        Number of output classes.
    pretrained : bool
        Use ImageNet pretrained weights.
    dropout : float
        Dropout rate in the classification head.
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b2",
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.backbone_name = backbone
        self.num_classes = num_classes

        if not TIMM_AVAILABLE:
            raise ImportError(
                "timm is required for pretrained backbones. "
                "Install with: pip install timm"
            )

        # Create backbone with timm (removes classification head)
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,          # Remove classifier head
            global_pool="avg",      # Global average pooling
        )

        n_features = self.backbone.num_features

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(n_features, 512),
            nn.ReLU(inplace=True),
            nn.LayerNorm(512),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes if num_classes > 2 else 1),
        )

        # Initialize classifier weights
        self._init_classifier()

        # Small initial logits avoid overconfident random heads during fine tuning.
        nn.init.normal_(self.classifier[-1].weight, std=0.01)
        nn.init.zeros_(self.classifier[-1].bias)

        # Freeze backbone by default (Phase 1 training)
        self.freeze_backbone()

    def _init_classifier(self):
        """Initialize classifier head with Kaiming normal."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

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
            Logits of shape (B, num_classes) or (B, 1) for binary.
        """
        features = self.backbone(x)       # (B, n_features)
        logits = self.classifier(features)  # (B, num_classes)
        return logits

    def freeze_backbone(self):
        """Freeze all backbone parameters (Phase 1: train head only)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self._frozen = True
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self._frozen:
            self.backbone.eval()
        return self

    def unfreeze_backbone(self, unfreeze_from: Optional[int] = None):
        """
        Unfreeze backbone parameters for fine-tuning (Phase 2).

        Parameters
        ----------
        unfreeze_from : int or None
            If None, unfreeze all layers.
            If int, unfreeze only the last N layers/blocks.
        """
        if unfreeze_from is None:
            # Unfreeze everything
            for param in self.backbone.parameters():
                param.requires_grad = True
        else:
            # Unfreeze last N blocks
            blocks = list(self.backbone.children())
            for block in blocks[-unfreeze_from:]:
                for param in block.parameters():
                    param.requires_grad = True
        self._frozen = False

    def get_last_conv_layer(self) -> nn.Module:
        """Return the last convolutional layer (for Grad-CAM)."""
        # For timm models, the feature extractor's last conv block
        for name, module in reversed(list(self.backbone.named_modules())):
            if isinstance(module, nn.Conv2d):
                return module
        return None

    def get_num_trainable_params(self) -> int:
        """Return the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_num_total_params(self) -> int:
        """Return the total number of parameters."""
        return sum(p.numel() for p in self.parameters())

    def summary(self):
        """Print model summary."""
        total = self.get_num_total_params()
        trainable = self.get_num_trainable_params()
        frozen = total - trainable
        print(f"\n  Model: MedicalClassifier ({self.backbone_name})")
        print(f"  Classes: {self.num_classes}")
        print(f"  Total params:     {total:>12,}")
        print(f"  Trainable params: {trainable:>12,}")
        print(f"  Frozen params:    {frozen:>12,}")
        print(f"  Backbone frozen:  {self._frozen}")
        print()


def build_classifier(
    task: str = "pneumonia",
    config: dict = None,
) -> MedicalClassifier:
    """
    Build a classifier for the given task.

    Parameters
    ----------
    task : str
        'pneumonia' or 'skin'
    config : dict or None
        Task-specific configuration from config.yaml

    Returns
    -------
    MedicalClassifier
    """
    defaults = {
        "pneumonia": {
            "backbone": "efficientnet_b2",
            "num_classes": 2,
            "dropout": 0.3,
        },
        "skin": {
            "backbone": "efficientnet_b1",
            "num_classes": 7,
            "dropout": 0.3,
        },
    }

    cfg = defaults.get(task, defaults["pneumonia"])
    if config:
        cfg.update({
            "backbone": config.get("backbone", cfg["backbone"]),
            "num_classes": config.get("num_classes", cfg["num_classes"]),
            "dropout": config.get("dropout", cfg.get("dropout", 0.3)),
        })

    model = MedicalClassifier(
        backbone=cfg["backbone"],
        num_classes=cfg["num_classes"],
        pretrained=(config or {}).get("pretrained", True),
        dropout=cfg["dropout"],
    )

    model.summary()
    return model
