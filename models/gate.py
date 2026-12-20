"""Single-image demonstration of the frozen gate, with an already aligned map."""

import torch
import torch.nn.functional as F


@torch.inference_mode()
def mask(image, coarse, score, tau_img, tau_pix, head=None, *, crop=None, size=None):
    """Input BCHW, B=1. crop is (top, left, height, width); size is original H,W."""
    if image.shape[:2] != (1, 3) or coarse.shape != image[:, :1].shape:
        raise ValueError("Expected 1x3xHxW image and 1x1xHxW coarse map")
    top, left, h, w = crop or (0, 0, *image.shape[-2:])
    size = size or (h, w)
    if not score > tau_img:
        return torch.zeros(size, dtype=torch.bool, device=image.device)
    if head is None:
        prob = coarse
    else:
        head.eval()
        logits = (
            head(image, coarse)
            if hasattr(head, "predict_fg_prob")
            else head(torch.cat([image, coarse], 1))
        )
        prob = logits.float().softmax(1)[:, 1:2]
    valid = prob[:, :, top : top + h, left : left + w]
    return F.interpolate(valid, size=size, mode="bilinear", align_corners=False)[0, 0] > tau_pix
