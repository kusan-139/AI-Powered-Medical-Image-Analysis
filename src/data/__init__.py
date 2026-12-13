"""
src/data/__init__.py
Data loading and dataset modules.
"""
# Ensure UTF-8 stdout is set before any print() calls
from utils.logger import get_logger  # noqa: F401 — triggers UTF-8 fix

from .data_loader import load_chest_xray, load_ham10000, load_brain_mri, load_oct
from .datasets import MedicalImageDataset, BrainMRIDataset, create_dataloaders
