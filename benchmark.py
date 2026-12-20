"""MT end-to-end timing. Includes disk input and image preprocessing."""

import argparse, sys, time
from pathlib import Path
from PIL import Image
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "detectors"))
import run as e
from controls import fit, heads


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--controls", type=Path)
    cli.add_argument("--pni-source", type=Path)
    args = cli.parse_args()
    e.out = args.run.resolve()
    cfg = e.get(e.out / "protocol.json")
    if cfg["dataset"] != "mt":
        cli.error("MT only")
    e.dataset = "mt"
    e.data = args.data.resolve()
    e.smoke = cfg["smoke"]
    e.H, e.W = cfg["canvas"]
    seq = e.split()["dev"]
    locks = e.get(e.out / "LOCK_BEFORE_TEST.json")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    e.seed()
    folder_out = ROOT / "generated" / "benchmarks" / e.out.parent.name / e.out.name
    reference = {}

    def get_head(tag):
        if tag in e.names:
            net = e.selected(tag)
            tau = locks[tag]["tau_pix"]
        else:
            folder = args.controls / f"{tag}_43"
            net = heads.build(tag, 43, args.pni_source).to(e.D)
            net.load_state_dict(e.load(folder / "best.pt"))
            net.eval()
            tau = e.get(folder / "lock.json")["tau_pix"]

        return net, tau

    def one(s, always=False):
        with Image.open(s.image_path) as f:
            im, _, x, y, w, h, oh, ow = e.letterbox_pair(
                f.convert("RGB"), Image.new("L", f.size), (e.W, e.H)
            )
        canvas = torch.zeros(1, 3, e.H, e.W, device=e.D)
        valid = torch.zeros_like(canvas[:, 0], dtype=torch.bool)
        valid[:, y : y + h, x : x + w] = True
        pixels = (
            np.asarray(im, np.float32) / 255.0 - e.IMAGENET_MEAN
        ) / e.IMAGENET_STD
        canvas[0, :, y : y + h, x : x + w] = torch.from_numpy(
            pixels.transpose(2, 0, 1)
        ).to(e.D)
        m, score = e.raw(u, coarse, canvas, valid)
        flag = bool(score[0] > locks[u]["tau"])
        if flag or (always and net is not None):
            m = e.norm(u, m, locks[u])
            box = (x, y, w, h, oh, ow)
            if tag.startswith("PPAC"):
                m = net.predict_fg_prob(canvas[:, :, y:y+h, x:x+w].contiguous(),
                                        m[:, None, y:y+h, x:x+w].contiguous())[:, 0]
                box = (0, 0, w, h, oh, ow)
            elif tag == "PNI":
                m = fit.forward(tag, net, canvas, m, valid)[:, 0].clamp(0, 1)
            elif net is not None:
                m = e.logits(tag, net, canvas, m).softmax(1)[:, 1]
        if flag:
            mask = e.restored(m[0], box).cpu().numpy() > tau
        else:
            mask = np.zeros((oh, ow), dtype=bool)
        assert mask.shape == (oh, ow)
        return flag

    def record(rep, auxiliary=False, always=False):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        if auxiliary:
            elapsed, flags = 0., []
            for s in seq:
                torch.cuda.synchronize()
                start = time.perf_counter()
                flags.append(one(s, always))
                torch.cuda.synchronize()
                elapsed += time.perf_counter() - start
        else:
            start = time.perf_counter()
            flags = [one(s) for s in seq]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        if flags != reference.setdefault(u, flags):
            raise RuntimeError("Alarm mismatch within detector")
        rows.append(dict(detector=u, tag=tag, mode="always" if always else "gated",
                         repeat=rep+1, n=len(seq), alarms=sum(flags),
                         ms=1000*elapsed/len(seq), MiB=torch.cuda.max_memory_allocated()/2**20))
        print(rows[-1], flush=True)

    rows = []
    for u in ("PC", "SSN"):
        coarse = e.detector(u)
        tasks = e.plans[u][:3]
        for rep in range(1 if e.smoke else 6):
            for tag in (tasks[::-1] if rep % 2 else tasks):
                net, tau = get_head(tag)
                for s in seq[:5]:
                    one(s)
                record(rep)
                del net
        del coarse
        e.free()
    e.table(folder_out / "timing.csv", rows)

    rows = []
    u = "SSN"
    coarse = e.detector(u)
    tasks = ["A1", "A2"]
    if args.controls:
        tasks.extend(["PPAC_matched", "PPAC_author", "PNI"])
    for reverse in range(1 if e.smoke else 2):
        for tag in (tasks[::-1] if reverse else tasks):
            net, tau = get_head(tag)
            modes = [False, True] if net is not None else [False]
            for s in seq[:5]:
                one(s, True)
            for always in (modes[::-1] if reverse else modes):
                for rep in range(1 if e.smoke else 3):
                    record(3*reverse + rep, auxiliary=True, always=always)
            del net
    e.table(folder_out / "auxiliary_timing.csv", rows)


if __name__ == "__main__":
    main()
