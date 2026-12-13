"""Decode supported source rasters; reject unvalidated DICOM conversion."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


def read_image(payload: bytes, filename: str) -> np.ndarray:
    suffix = Path(filename).suffix.lower()
    if suffix in {".dcm", ".dicom"} or payload[128:132] == b"DICM":
        raise ValueError("DICOM abstention: these models were trained on source rasters, not a validated DICOM conversion pipeline.")
    try:
        with Image.open(BytesIO(payload)) as image:
            if getattr(image, 'n_frames', 1) != 1:
                raise ValueError('Use a single raster image; multi-frame volumes are not supported.')
            if image.mode not in {"L", "RGB", "RGBA"}:
                raise ValueError("Unsupported bit depth or channel format. Use source 8-bit rasters.")
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise ValueError("Could not decode the image.") from error
