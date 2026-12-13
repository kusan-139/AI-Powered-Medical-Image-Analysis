"""Checkpoint filenames for the original dashboard and archived studies."""
from pathlib import Path

PUBLISHED = {
    "brain": "brain_unet_resnet34.pt",
    "pneumonia": "pneumonia_efficientnet_b2.pt",
    "skin": "skin_efficientnet_b1.pt",
    "oct": "oct_best.pt",
}


def study_path(root, recorded):
    """Resolve old paths without rewriting frozen study manifests."""
    path = Path(recorded)
    if path.parent == Path("models/saved"):
        for task, filename in PUBLISHED.items():
            if path.name == f"{task}_best.pt":
                return root / path.parent / filename
    return root / path
