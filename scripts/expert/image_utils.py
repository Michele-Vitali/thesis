import numpy as np
from PIL import Image
from scripts.expert import settings

def to_dataset_image(raw: np.ndarray) -> np.ndarray:
    img = np.asarray(raw)
    if img.dtype != np.uint8:
        img = np.clip(img * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    expected = (settings.dataset_image_height, settings.dataset_image_width, 3)
    if img.shape != expected:
        raise ValueError(f"Unexpected render shape {img.shape}, expected {expected}")

    img = np.flipud(img)

    return np.ascontiguousarray(img)