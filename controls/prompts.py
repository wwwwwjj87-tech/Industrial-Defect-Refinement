import numpy as np
import cv2
import sys
from pathlib import Path
from PIL import Image

MAX_COMPONENTS = 8
BOX_EXPAND_PX = 2
CONNECTIVITY = 8
TAU_PIX = 0.6


def generate_prompts_from_r0_coarse(
    coarse_prob_orig: np.ndarray,
    tau_pix: float = TAU_PIX,
    max_components: int = MAX_COMPONENTS,
    box_expand_px: int = BOX_EXPAND_PX,
) -> dict:
    """Build box+positive-point prompts from an original-size R0 coarse probability map.

    This function does not accept or read GT.
    """
    if coarse_prob_orig.ndim != 2:
        raise ValueError("coarse_prob_orig must be HxW")
    oh, ow = coarse_prob_orig.shape
    binary = (coarse_prob_orig > tau_pix).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=CONNECTIVITY)
    components = []
    for lab in range(1, n):
        ys, xs = np.where(labels == lab)
        if ys.size == 0:
            continue
        vals = coarse_prob_orig[ys, xs]
        max_prob = float(vals.max())
        peak_candidates = np.flatnonzero(vals == vals.max())
        # Deterministic peak: topmost, then leftmost.
        peak_order = np.lexsort((xs[peak_candidates], ys[peak_candidates]))
        pi = peak_candidates[peak_order[0]]
        py, px = int(ys[pi]), int(xs[pi])
        min_x, max_x = int(xs.min()), int(xs.max())
        min_y, max_y = int(ys.min()), int(ys.max())
        top_left = (min_y, min_x)
        x0 = max(0, min_x - box_expand_px)
        y0 = max(0, min_y - box_expand_px)
        x1 = min(ow - 1, max_x + box_expand_px)
        y1 = min(oh - 1, max_y + box_expand_px)
        components.append(
            {
                "label": int(lab),
                "max_prob": max_prob,
                "top_left_yx": [min_y, min_x],
                "tight_xyxy": [min_x, min_y, max_x, max_y],
                "box_xyxy_inclusive": [x0, y0, x1, y1],
                "point_xy": [px, py],
                "area": int(ys.size),
            }
        )
    components.sort(key=lambda c: (-c["max_prob"], c["top_left_yx"][0], c["top_left_yx"][1]))
    n_total = len(components)
    n_omitted = max(0, n_total - max_components)
    kept = components[:max_components]
    return {
        "n_components_total": n_total,
        "n_omitted": n_omitted,
        "over_limit": bool(n_omitted > 0),
        "prompts": kept,
        "image_hw": [oh, ow],
    }


def make_sam(path):
    sys.path.insert(0, str(Path(__file__).parent / "vendor"))
    from segment_anything import SamPredictor, sam_model_registry

    return SamPredictor(sam_model_registry["vit_b"](checkpoint=str(path)).cuda().eval())


def segment(predictor, source, p, tau):
    prompts = generate_prompts_from_r0_coarse(p, tau)["prompts"]
    mask = np.zeros_like(p, dtype=bool)
    if prompts:
        with Image.open(source) as image:
            predictor.set_image(np.array(image.convert("RGB")))
        for q in prompts:
            m, _, _ = predictor.predict(
                point_coords=np.asarray([q["point_xy"]], np.float32),
                point_labels=np.array([1]),
                box=np.array(q["box_xyxy_inclusive"], np.float32),
                multimask_output=False,
                return_logits=False,
            )
            mask |= m[0]
        predictor.reset_image()
    return mask
