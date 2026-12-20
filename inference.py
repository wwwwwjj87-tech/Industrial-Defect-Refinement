"""Single-image inference from a completed local dataset run."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--run", type=Path, default=ROOT / "generated/ksdd2/full")
    parser.add_argument("--tag", default="A2", choices="A1 A2 A3 A4 A5 A6 B1 B2".split())
    args = parser.parse_args()
    if not (args.run / "LOCK_BEFORE_TEST.json").is_file():
        parser.error("Missing trained run. Supply --run pointing at a locked dataset run.")
    if not args.image.is_file():
        parser.error("Missing input image")
    import numpy as np
    import torch
    from PIL import Image

    sys.path.insert(0, str(ROOT / "detectors"))
    import run as engine

    engine.out = args.run.resolve()
    protocol = engine.get(engine.out / "protocol.json")
    engine.dataset = protocol["dataset"]
    engine.H, engine.W = protocol["canvas"]
    tag = args.tag
    detector = next(u for u, tags in engine.plans.items() if tag in tags)
    locks = engine.get(engine.out / "LOCK_BEFORE_TEST.json")
    cal = locks[detector]
    threshold = locks[tag]["tau_pix"]
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    engine.seed()
    with Image.open(args.image) as source:
        image, _, x, y, w, h, oh, ow = engine.letterbox_pair(
            source.convert("RGB"), Image.new("L", source.size), (engine.W, engine.H)
        )
    canvas = torch.zeros((1, 3, engine.H, engine.W), device=engine.D)
    valid = torch.zeros_like(canvas[:, 0], dtype=torch.bool)
    valid[:, y : y + h, x : x + w] = True
    pixels = torch.from_numpy(np.array(image)).to(engine.D).float() / 255
    mu = torch.as_tensor(engine.IMAGENET_MEAN, device=engine.D)
    sd = torch.as_tensor(engine.IMAGENET_STD, device=engine.D)
    canvas[0, :, y : y + h, x : x + w] = ((pixels - mu) / sd).permute(2, 0, 1)
    with torch.no_grad():
        model = engine.detector(detector)
        coarse, score = engine.raw(detector, model, canvas, valid)
        if not torch.isfinite(score).all() or not torch.isfinite(coarse).all():
            raise ValueError("Nonfinite detector output")
        alarm = score.cpu() > cal["tau"]
        mask = np.zeros((oh, ow), dtype=np.uint8)
        if alarm.item():
            coarse = engine.norm(detector, coarse, cal)
            head = engine.selected(tag)
            prob = (
                coarse
                if head is None
                else engine.logits(tag, head, canvas, coarse).softmax(1)[:, 1]
            )
            original = engine.restored(prob[0], (x, y, w, h, oh, ow))
            if not torch.isfinite(original).all():
                raise ValueError("Nonfinite mask")
            mask = (original.cpu().numpy() > threshold).astype(np.uint8) * 255
    path = ROOT / "generated" / "masks" / f"{args.image.stem}_{tag}.png"
    path.parent.mkdir(exist_ok=True, parents=True)
    Image.fromarray(mask).save(path)
    print(f"{detector} score={score.item():.6f} alarm={alarm.item()} mask={path}")


if __name__ == "__main__":
    main()
