"""Run controls on a completed train.py run, without changing its files."""

import argparse, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "--run", type=Path, required=True, help="completed MT or individual KSDD1 fold"
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=["seeds", "architecture", "erosion", "noblur", "ppac", "pni", "sam", "all"],
        default=["all"],
    )
    parser.add_argument("--pni-source", type=Path)
    parser.add_argument("--sam-weight", type=Path)
    args = parser.parse_args()
    base = args.run.resolve()
    if not (base / "DONE.json").exists():
        parser.error("Finish the main experiment first")
    sys.path.insert(0, str(ROOT / "detectors"))
    import run as e
    import torch, numpy as np, cv2
    from controls import heads, fit, prompts

    cfg = e.get(base / "protocol.json")
    e.dataset = cfg["dataset"]
    if e.dataset not in ("mt", "ksdd1"):
        parser.error("Use MT or KSDD1")
    e.fold = cfg["fold"] or 0
    e.H, e.W = cfg["canvas"]
    e.out, e.data, e.smoke = base, args.data.resolve(), cfg["smoke"]
    e.supervised.CANVAS_WH = (e.W, e.H)
    e.sets = e.split()
    if e.digest(e.splits.manifest(e.dataset, e.fold)) != cfg["split_hash"]:
        raise ValueError("Split mismatch")
    for k in ("train", "dev"):
        assert [r.name for r in e.sets[k]] == cfg[k + "_names"]
    e.mu = torch.tensor(e.IMAGENET_MEAN, device=e.D)[None, :, None, None]
    e.sd = torch.tensor(e.IMAGENET_STD, device=e.D)[None, :, None, None]
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    mt = e.dataset == "mt"
    supported = {"seeds", "erosion"} | (
        {"noblur", "architecture", "ppac", "pni", "sam"} if mt else set()
    )
    groups = supported if "all" in args.groups else set(args.groups)
    if groups - supported:
        parser.error("KSDD1 supports seeds and erosion")
    if "pni" in groups and (
        not args.pni_source or not (args.pni_source / "refinement/model.py").is_file()
    ):
        parser.error("Provide --pni-source or select groups explicitly")
    if "sam" in groups and (not args.sam_weight or not args.sam_weight.is_file()):
        parser.error("Provide official --sam-weight or select groups explicitly")
    locks = e.get(base / "LOCK_BEFORE_TEST.json")
    cutoff = locks["small_cut"]
    tau = locks["A1"]["tau_pix"]
    dest = (
        ROOT
        / "generated"
        / "controls"
        / e.dataset
        / ("smoke" if e.smoke else "full")
        / f"fold{e.fold}"
    )
    import hashlib

    identity = hashlib.sha256()
    for f in [
        base / "protocol.json",
        base / "LOCK_BEFORE_TEST.json",
        base / "SSN/final.sha.json",
        Path(__file__),
        *sorted((ROOT / "controls").rglob("*.py")),
    ]:
        identity.update(f.read_bytes())
    dest = dest / identity.hexdigest()[:12]
    dest.mkdir(parents=True, exist_ok=True)
    e.js(dest.parent / "location.json", dict(relative=dest.relative_to(ROOT).as_posix()))
    print("Results", dest, flush=True)
    e.js(
        dest / "source.json",
        dict(dataset=e.dataset, fold=e.fold, smoke=e.smoke, sha256=identity.hexdigest()),
    )

    def load(part, seq):
        z = e.load(base / "SSN" / (part + ".pt"))
        im = e.Images(seq)
        assert len(seq) == len(z["scores"])
        return im, z["coarse"].to(e.D), z["scores"].cpu() > locks["SSN"]["tau"]

    dev, dm, da = load("dev", e.sets["dev"])
    jobs = []
    paired = []
    if "seeds" in groups:
        if mt:
            jobs.extend(("R1", i) for i in (43, 44, 45))
        paired = [(name, i) for i in ([43, 44, 45] if mt else [43])
                  for name in (["R1", "Unit", "Tiny"] if mt else ["R1", "Unit"])]
    if "architecture" in groups:
        jobs += [(k, 43) for k in ["R1", "Unit", "NoGN", "Depth3", "Width16", "Plain"]]
    if "ppac" in groups:
        jobs.extend([("PPAC_matched", 43), ("PPAC_author", 43)])
    if "pni" in groups:
        jobs.append(("PNI", 43))
    jobs = list(dict.fromkeys(jobs))
    if jobs:
        images = e.Images(e.sets["train"])
        coarse = e.cache("SSN")
        for name, i in jobs:
            fit.train(name, i, dest / f"{name}_{i}", images, coarse, dev, dm, da, args.pni_source)
            e.free()
        del images, coarse
        e.free()

    @torch.no_grad()
    def rebuild(im, train=False):
        # Keep the original sample-major flip order of the paired runs.
        net = e.detector("SSN")
        batch = 8 if mt else 1
        count = len(im.seq) * (4 if train else 1)
        result = torch.empty((count, e.H, e.W), device=e.D,
                             dtype=torch.float16 if train else torch.float32)
        for start in range(0, count, batch):
            keys = list(range(start, min(start + batch, count)))
            ii = [k // 4 for k in keys] if train else keys
            x, valid = im.batch(ii)
            if train:
                e.flip(x, im.box, keys)
            result[start:start + batch] = e.raw("SSN", net, x, valid)[0]
        return result

    def paired_label(name, i):
        return ("paired_" if name == "R1" or (name == "Unit" and mt) else "") + f"{name}_{i}"

    if paired:
        images = e.Images(e.sets["train"])
        paired_dev = rebuild(dev)
        paired_train = rebuild(images, train=True)
        for name, i in paired:
            fit.train(name, i, dest / paired_label(name, i), images, paired_train,
                      dev, paired_dev, da, None, paired=True)
        del images, paired_dev, paired_train
        e.free()

    def measure(im, alarm, maps, t, r=0, sam=None):
        rows = []
        kernel = (
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)) if r else None
        )
        for j, s in enumerate(im.seq):
            gt = e.gt(s)
            flag = bool(alarm[j])
            y = np.zeros_like(gt)
            if flag:
                p = e.restored(maps[j], im.box[j]).cpu().numpy()
                if not np.isfinite(p).all():
                    raise ArithmeticError(s.name)
                y = p > t if sam is None else prompts.segment(sam, s.image_path, p, t)
                if r:
                    y = cv2.erode(
                        y.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
                    ).astype(bool)
            a, b, hit = int(gt.sum()), int(y.sum()), int((y & gt).sum())
            rows.append(
                dict(
                    id=s.name,
                    gt=a,
                    pred=b,
                    tp=hit,
                    fp=b - hit,
                    alarm=flag,
                    small=bool(a and a / gt.size <= cutoff),
                    dice=2 * hit / (a + b) if a else None,
                    ape_pct=100 * abs(b - a) / a if a else None,
                )
            )
        return rows

    def report(label, im, alarm, maps, t, r=0, sam=None):
        rows = measure(im, alarm, maps, t, r, sam)
        e.table(dest / (label + ".csv"), rows)
        summary = dict(tau_pix=t, radius=r, **e.metrics(rows))
        e.js(dest / (label + ".json"), summary)
        print(label, summary["dice"], flush=True)

    if "erosion" in groups:
        grid = []
        for t in e.grid:
            for radius in (0, 1, 2, 3, 4, 6, 8, 12):
                z = e.metrics(measure(dev, da, dm, t, radius))
                grid.append(dict(t=t, r=radius, dice=z["dice"], fp=z["bg_fp"]))
        e.table(dest / "erosion_grid.csv", grid)
        key = lambda x: (x["dice"], -x["fp"], -x["r"], x["t"])
        selection = {
            "joint": max(grid, key=key),
            "fixed": max((x for x in grid if x["t"] == tau), key=key),
        }
        e.js(dest / "erosion_lock.json", selection)
    if "noblur" in groups:
        model = e.detector("SSN")
        model.anomaly_map_generator.blur = torch.nn.Identity()
        no_dev, _ = e.infer("SSN", model, dev)
        curve = e.sweep(0, dev, no_dev, da)
        e.table(dest / "noblur_grid.csv", curve)
        new_tau = max(curve, key=e.rank)["tau_pix"]
        e.js(dest / "noblur_lock.json", max(curve, key=e.rank))
    if "pni" in groups:
        net = heads.build("PNI", 43, args.pni_source).to(e.D)
        net.load_state_dict(e.load(dest / "PNI_43/best.pt"))
        report(
            "PNI_dev",
            dev,
            da,
            fit.predict("PNI", net, dev, dm, da),
            e.get(dest / "PNI_43/lock.json")["tau_pix"],
        )
        del net
        e.free()
    if groups == {"pni"}:
        return
    test, tm, ta = load("held", e.samples_test())
    report("direct", test, ta, tm, tau)
    report("direct_060", test, ta, tm, 0.60)
    if "seeds" in groups:
        for tag in ("A2", "B2"):
            net = e.selected(tag)
            report(tag + "_060", test, ta, e.predict(tag, net, test, tm, ta), 0.60)
            del net
    if "erosion" in groups:
        for k, q in selection.items():
            report("erosion_" + k, test, ta, tm, q["t"], q["r"])
    if "noblur" in groups:
        maps, _ = e.infer("SSN", model, test)
        report("noblur", test, ta, maps, new_tau)
        report("noblur_fixed", test, ta, maps, tau)
        del model
    for name, i in jobs:
        if name == "PNI":
            continue
        label = f"{name}_{i}"
        net = heads.build(name, i).to(e.D)
        net.load_state_dict(e.load(dest / label / "best.pt"))
        maps = fit.predict(name, net, test, tm, ta)
        report(label, test, ta, maps, e.get(dest / label / "lock.json")["tau_pix"])
        if name == "R1" or name.startswith("PPAC"):
            report(label + "_060", test, ta, maps, 0.6)
        del net
    if paired:
        paired_test = rebuild(test)
        for name, i in paired:
            label = paired_label(name, i)
            net = heads.build(name, i).to(e.D)
            net.load_state_dict(e.load(dest / label / "best.pt"))
            maps = fit.predict(name, net, test, paired_test, ta, paired=True)
            report(label, test, ta, maps, e.get(dest / label / "lock.json")["tau_pix"])
            del net
        del paired_test
    if "sam" in groups:
        report("SAM", test, ta, tm, tau, sam=prompts.make_sam(args.sam_weight))


if __name__ == "__main__":
    main()
