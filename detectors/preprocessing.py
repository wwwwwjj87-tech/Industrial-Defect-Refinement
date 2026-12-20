from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from PIL import Image


@dataclass(frozen=True)
class Sample:
    image_path: Path
    mask_path: Path
    is_positive: bool
    name: str


def letterbox_pair(image, mask, canvas_wh, allow_upscale=False):
    ow, oh = image.size
    tw, th = canvas_wh
    scale = min(tw / ow, th / oh)
    if not allow_upscale:
        scale = min(1.0, scale)
    w, h = min(tw, max(1, round(ow * scale))), min(th, max(1, round(oh * scale)))
    x, y = (tw - w) // 2, (th - h) // 2
    image = image.resize((w, h), Image.Resampling.BILINEAR) if (w, h) != (ow, oh) else image
    mask = mask.resize((w, h), Image.Resampling.NEAREST) if (w, h) != (ow, oh) else mask
    return image, mask, x, y, w, h, oh, ow


def binary_mask(image):
    """Palette BMP labels in KSDD1 encode foreground by RGB, not index."""
    import numpy as np

    values = (
        np.asarray(image.convert("RGB")).max(2)
        if image.mode == "P"
        else np.asarray(image.convert("L"))
    )
    return Image.fromarray((values > 0).astype(np.uint8) * 255)
