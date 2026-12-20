"""PatchCore development audit. No test loader or refiner training."""

from pathlib import Path
import os, sys, json, csv, time, gc, hashlib, platform, shutil, contextlib, io

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "detectors"))
from upstream import *
from preprocessing import binary_mask
from PIL import Image
import torchvision, scipy
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = ROOT / "controls/pc_dev"
DEVICE = torch.device("cuda")
SETS = ["mt", "ksdd1_fold0", "ksdd1_fold1", "ksdd1_fold2"]
RATIOS = ["legacy1", "nested1", "nested5", "nested10"]
GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def atomic(path, fn):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        fn(f)
    os.replace(tmp, path)


def save(p, d):
    atomic(
        p,
        lambda f: f.write(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False).encode()),
    )


def table(p, rows):
    if not rows:
        return
    buf = io.StringIO()
    w = csv.DictWriter(buf, rows[0])
    w.writeheader()
    w.writerows(rows)
    atomic(p, lambda f: f.write(buf.getvalue().encode("utf-8-sig")))


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def pre(r, hw):
    H, W = hw
    with Image.open(DATA / r["image"]) as im:
        im = im.convert("RGB")
        ow, oh = im.size
        s = min(W / ow, H / oh, 1.0)
        w, h = min(W, max(1, round(ow * s))), min(H, max(1, round(oh * s)))
        x, y = (W - w) // 2, (H - h) // 2
        if "box" in r:
            assert r["box"] == [x, y, w, h]
        a = np.array(im.resize((w, h), Image.Resampling.BILINEAR), np.float32) / 255.0
    arr = np.zeros((H, W, 3), np.float32)
    valid = np.zeros((H, W), np.uint8)
    arr[y : y + h, x : x + w] = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
        [0.229, 0.224, 0.225], np.float32
    )
    valid[y : y + h, x : x + w] = 1
    return torch.from_numpy(arr.transpose(2, 0, 1)), valid


def batch(rr, hw):
    x, v = zip(*(pre(r, hw) for r in rr))
    return torch.stack(x), np.stack(v)


def sample(a, p):
    s = pc_sampler.ApproximateGreedyCoresetSampler(
        percentage=p,
        device=DEVICE,
        number_of_starting_points=10,
        dimension_to_project_features_to=128,
    )
    with open(os.devnull, "w") as null, contextlib.redirect_stderr(null):
        return s.run(a)


def extract(net, rr, hw):
    # Gather only valid patches; avoid retaining two full copies of a 64-image chunk.
    a = None
    n = 0
    for i in range(0, len(rr), 4):
        x, v = batch(rr[i : i + 4], hw)
        z, sh = net._embed(x.to(DEVICE), provide_patch_shapes=True)
        gh, gw = sh[0]
        keep = (
            F.interpolate(torch.from_numpy(v[:, None]).float(), (gh, gw), mode="nearest")
            .numpy()
            .reshape(-1)
            > 0
        )
        if a is None:
            a = np.empty((len(rr) * gh * gw, 1024), np.float32)
        nn = int(keep.sum())
        a[n : n + nn] = np.asarray(z)[keep]
        n += nn
    return a[:n]


def banks(net, ds, folder, smoke):
    train = ds["train"][:4] if smoke else ds["train"]
    parts = []
    total = 0
    seconds = 0
    mem = 0
    for st in range(0, len(train), 64):
        p = folder / "resume" / f"chunk_{st:04}.npz"
        if p.exists():
            with np.load(p) as z:
                selected = z["selected"]
                n = int(z["n"])
                dt = float(z["dt"])
                peak = float(z["peak"])
                np.random.set_state(
                    ("MT19937", z["keys"], int(z["pos"]), int(z["gauss"]), float(z["cached"]))
                )
                torch.set_rng_state(torch.from_numpy(z["rng"]))
        else:
            torch.cuda.reset_peak_memory_stats()
            start = sync()
            a = extract(net, train[st : st + 64], ds["hw"])
            n = len(a)
            selected = sample(a, 0.1)
            dt = sync() - start
            peak = torch.cuda.max_memory_allocated() / 2**20
            del a
            _, keys, pos, gauss, cached = np.random.get_state()
            atomic(
                p,
                lambda f: np.savez(
                    f,
                    selected=selected,
                    n=n,
                    dt=dt,
                    peak=peak,
                    keys=keys,
                    pos=pos,
                    gauss=gauss,
                    cached=cached,
                    rng=torch.get_rng_state().numpy(),
                ),
            )
        assert selected.shape == (int(n * 0.1), 1024)
        parts.append((selected, n))
        total += n
        seconds += dt
        mem = max(mem, peak)
        print(
            ds["name"],
            "normal images",
            min(st + 64, len(train)),
            "/",
            len(train),
            "patches",
            n,
            "seconds",
            round(dt, 1),
            flush=True,
        )
    if not smoke:
        assert total == ds["reference"]["n_raw_patches"], (total, ds["reference"])

    def prefix(p):
        return np.concatenate([x[: int(n * p)] for x, n in parts])

    for tag in RATIOS:
        if (folder / tag / "metrics.json").exists():
            continue
        start = sync()
        if tag == "legacy1":
            cached = folder / "resume/legacy.npz"
            if cached.exists():
                with np.load(cached) as z:
                    bank = z["bank"]
                    extra = float(z["extra"])
            else:
                bank = sample(prefix(0.05), 0.20)
                extra = sync() - start
                atomic(cached, lambda f: np.savez(f, bank=bank, extra=extra))
            if not smoke:
                assert len(bank) == ds["reference"]["n_coreset_vectors"]
        else:
            bank = prefix(int(tag[6:]) / 100)
            extra = sync() - start
        yield tag, bank, dict(
            raw_patches=total,
            vectors=len(bank),
            actual_fraction=len(bank) / total,
            shared_build_s=seconds,
            shared_build_peak_MiB=mem,
            assembly_s=extra,
        )
        del bank


def make(ds):
    return build_patchcore((3, *ds["hw"]), DEVICE, seed=43)


def pixel_metrics(pairs):
    """Exact pooled AUROC (half-credit ties) and non-interpolated AP, no histogram binning."""
    neg = np.concatenate([a[~g] for a, g in pairs])
    neg.sort()
    p = np.concatenate([a[g] for a, g in pairs])
    vals, count = np.unique(p, return_counts=True)
    lt = np.searchsorted(neg, vals, "left")
    le = np.searchsorted(neg, vals, "right")
    auc = np.dot(count.astype(float), lt + le) / (2 * len(p) * len(neg))
    tp = count[::-1].cumsum()[::-1]
    ap = np.dot(count, tp / (tp + (len(neg) - lt))) / len(p)
    return float(auc), float(ap)


def restore(a, box, hw):
    x, y, w, h = box
    return F.interpolate(
        torch.from_numpy(a[None, None, y : y + h, x : x + w]),
        size=hw,
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()


def evaluate(net, ds, tag, bank, summary, folder, smoke):
    target = folder / tag
    dev = ds["dev"]
    ref = ds["reference"]
    if smoke:
        dev = [next(r for r in dev if r["positive"] == k) for k in (True, False)]
    torch.cuda.reset_peak_memory_stats()
    net.anomaly_scorer.nn_method.chunk_size = 4096 if tag == "legacy1" else 1024
    net.anomaly_scorer.fit(detection_features=[bank])
    x, v = batch(dev, ds["hw"])
    # Consistent batch of four. Time the upstream forward path with prepared inputs.
    predict_raw_maps_and_scores(net, x[:1], v[:1])
    start = sync()
    maps, scores = predict_raw_maps_and_scores(net, x, v)
    ms = (sync() - start) * 1000 / len(dev)
    peak = torch.cuda.max_memory_allocated() / 2**20
    del x
    assert np.isfinite(maps).all()
    pos = np.array([r["positive"] for r in dev], bool)
    negs = scores[~pos]
    budget = len(negs) * 5 // 100
    if not smoke:
        assert budget == ref["fpr_budget"]
    tau = float(sorted(negs, reverse=True)[budget])
    alarm = scores > tau
    assert alarm[~pos].sum() <= budget
    lo, hi = np.quantile(maps[v > 0], [0.05, 0.995])
    assert hi > lo
    del v
    gt = [np.asarray(binary_mask(Image.open(DATA / r["mask"]))) > 0 for r in dev]
    assert np.array_equal(pos, [bool(g.any()) for g in gt])
    views = [restore(a, r["box"], g.shape) for a, r, g in zip(maps, dev, gt)]
    auc, ap = pixel_metrics(list(zip(views, gt)))
    del views
    prob = [
        restore(np.clip((a - float(lo)) / float(hi - lo), 0.0, 1.0), r["box"], g.shape)
        for a, r, g in zip(maps, dev, gt)
    ]
    del maps

    def avg(x):
        return float(np.mean(x)) if x else None

    sweep = []
    cases = []
    for t in GRID:
        rows = []
        for j, (r, g, p) in enumerate(zip(dev, gt, prob)):
            mask = (p > t) & alarm[j]
            n = int(g.sum())
            m = int(mask.sum())
            hit = int((mask & g).sum())
            rows.append(
                dict(
                    id=r["id"],
                    positive=bool(n),
                    small=bool(n and g.mean() <= ref["small_cutoff_q25"]),
                    score=float(scores[j]),
                    alarmed=bool(alarm[j]),
                    gt=n,
                    pred=m,
                    fp=m - hit,
                    fn=n - hit,
                    dice=2 * hit / (n + m) if n else None,
                )
            )
        pp = [r for r in rows if r["positive"]]
        sm = [r for r in pp if r["small"]]

        def sub(v):
            return avg([r["dice"] for r in v])

        def cond(v):
            return [r for r in v if r["alarmed"]]

        sweep.append(
            dict(
                tau_pix=t,
                dice=sub(pp),
                small_dice=sub(sm),
                conditional=sub(cond(pp)),
                small_conditional=sub(cond(sm)),
                defects=len(pp),
                alarmed_defects=len(cond(pp)),
                small=len(sm),
                alarmed_small=len(cond(sm)),
                oversize=sum(r["pred"] > 2 * r["gt"] for r in sm),
                zero_overlap=sum(r["dice"] == 0 for r in pp),
                bg_fp=sum(r["fp"] for r in pp),
                normal_fp=sum(r["fp"] for r in rows if not r["positive"]),
                normal_masks=sum(r["pred"] > 0 and not r["positive"] for r in rows),
            )
        )
        cases.append(rows)
    k = max(
        range(len(sweep)),
        key=lambda j: (sweep[j]["dice"], -sweep[j]["bg_fp"], sweep[j]["tau_pix"]),
    )
    best = sweep[k]
    info = dict(
        dataset=ds["name"],
        method=tag,
        image_auroc=float(roc_auc_score(pos, scores)),
        pixel_auroc=auc,
        pixel_ap=ap,
        alarm_recall=float(alarm[pos].mean()),
        normal_fpr=float(alarm[~pos].mean()),
        normal_alarms=int(alarm[~pos].sum()),
        normal_count=len(negs),
        tau_img=tau,
        d_low=float(lo),
        d_high=float(hi),
        **best,
        **summary,
        upstream_ms_image=ms,
        inference_peak_MiB=peak,
        gpu=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__),
    )
    if tag == "legacy1" and not smoke:
        prev = np.asarray(ds["ref_scores"])
        check = dict(
            max_score_error=float(abs(scores - prev).max()),
            gate_changes=int(((prev > ref["tau_img"]) != alarm).sum()),
            tau_pix_original=ref["p1_locked_tau_pix"],
            tau_pix_now=best["tau_pix"],
            dice_change=best["dice"] - ref["p1_dev_dice_pos"],
            small_change=best["small_dice"] - ref["p1_dev_dice_small"],
        )
        save(target / "reference_check.json", check)
        print("Original recipe comparison", check, flush=True)
    table(target / "thresholds.csv", sweep)
    table(target / "per_image.csv", cases[k])
    render(target, tag, ds, dev, gt, prob, cases[k], best["tau_pix"])
    print(
        ds["name"],
        tag,
        "Dice",
        round(best["dice"], 5),
        "img AUC",
        round(info["image_auroc"], 4),
        "pixel AP",
        round(ap, 4),
        flush=True,
    )
    save(target / "metrics.json", info)
    net.anomaly_scorer.nn_method.reset_index()


def render(target, tag, ds, dev, gt, prob, rows, t):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ids = [i for i, r in enumerate(dev) if r["positive"]][:5] + [
        next(i for i, r in enumerate(dev) if not r["positive"])
    ]
    fig, axes = plt.subplots(len(ids), 4, figsize=(10, 2.6 * len(ids)), squeeze=False)
    for line, i in enumerate(ids):
        r = rows[i]
        p = prob[i]
        g = gt[i]
        pred = (p > t) & r["alarmed"]
        for j, a in enumerate(
            [np.asarray(Image.open(DATA / dev[i]["image"]).convert("RGB")), g, p, pred]
        ):
            ax = axes[line, j]
            ax.imshow(
                a, cmap="inferno" if j == 2 else "gray", vmin=0, vmax=1, interpolation="nearest"
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if not line:
                ax.set_title(["Image", "Annotation", "Normalized map", "Gated mask"][j])
        axes[line, 0].set_xlabel(r["id"])
        axes[line, 2].set_xlabel("Score %.4f" % r["score"])
        axes[line, 3].set_xlabel(
            ("Alarm" if r["alarmed"] else "No alarm")
            + ("   Dice %.3f" % r["dice"] if g.any() else "   Normal")
        )
    fig.suptitle(ds["name"] + "    /    " + tag + "    /    development only")
    fig.tight_layout()
    fig.savefig(target / "examples.png", dpi=130)
    plt.close(fig)


def aggregate(dest):
    results = [
        load(dest / d / t / "metrics.json")
        for d in SETS
        for t in RATIOS
        if (dest / d / t / "metrics.json").is_file()
    ]
    table(dest / "all_results.csv", results)
    table(dest / "controlled_12.csv", [r for r in results if r["method"] != "legacy1"])
    table(
        dest / "historical_checks.csv",
        [
            dict(dataset=d, **load(dest / d / "legacy1/reference_check.json"))
            for d in SETS
            if (dest / d / "legacy1/reference_check.json").exists()
        ],
    )
    save(dest / "summary.json", results)
    pooled = []
    for tag in RATIOS:
        rr = [r for r in results if r["method"] == tag and r["dataset"] != "mt"]
        if len(rr) != 3:
            continue

        def w(key, n):
            den = sum(r[n] for r in rr)
            return sum((r[key] or 0) * r[n] for r in rr) / den if den else None

        pooled.append(
            dict(
                method=tag,
                dev_image_occurrences=sum(r["defects"] + r["normal_count"] for r in rr),
                dice=w("dice", "defects"),
                small_dice=w("small_dice", "small"),
                alarm_recall=w("alarm_recall", "defects"),
                conditional=w("conditional", "alarmed_defects"),
                macro_image_auroc=float(np.mean([r["image_auroc"] for r in rr])),
                macro_pixel_auroc=float(np.mean([r["pixel_auroc"] for r in rr])),
                macro_pixel_ap=float(np.mean([r["pixel_ap"] for r in rr])),
            )
        )
    table(dest / "ksdd_dev_descriptive.csv", pooled)
    return results


def run(dest, targets=SETS, smoke=False):
    assert torch.cuda.is_available(), "Select GPU runtime"
    assert all(d in SETS for d in targets)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    path = Path(dest) / ("smoke" if smoke else "results")
    path.mkdir(parents=True, exist_ok=True)
    env = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),
        cuda=torch.version.cuda,
        numpy=str(np.__version__),
        scipy=scipy.__version__,
        python=platform.python_version(),
        seed=43,
    )
    print("Environment", env, flush=True)
    truth = np.array([0, 0, 1, 1, 0, 1], bool)
    scores = np.array([0.1, 0.5, 0.5, 0.4, 0.5, 0.9])
    np.testing.assert_allclose(
        pixel_metrics([(scores, truth)]),
        [roc_auc_score(truth, scores), average_precision_score(truth, scores)],
    )
    for d in targets:
        folder = path / d
        ds = load(BASE / (d + ".json"))
        if all((folder / tag / "metrics.json").is_file() for tag in RATIOS):
            print("Completed", d)
            continue
        signature = dict(
            env=env,
            data=hashlib.sha256((BASE / (d + ".json")).read_bytes()).hexdigest(),
            mode="smoke" if smoke else "dev",
            version=1,
        )
        if (folder / "environment.json").exists():
            assert (
                load(folder / "environment.json") == signature
            ), "Runtime changed mid-fold. Choose original runtime or new run ID to avoid mixing banks."
        save(folder / "environment.json", signature)
        with torch.no_grad():
            net = make(ds)
            for tag, b, info in banks(net, ds, folder, smoke):
                print("Evaluating", d, tag, len(b), flush=True)
                evaluate(net, ds, tag, b, info, folder, smoke)
                aggregate(path)
                del b
                gc.collect()
                torch.cuda.empty_cache()
            del net
        gc.collect()
        torch.cuda.empty_cache()
    aggregate(path)
    print("Completed", targets, flush=True)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--dataset", choices=["mt", "ksdd1"], required=True)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    DATA = args.root.resolve()
    run(ROOT / "generated" / "pc_audit", ["mt"] if args.dataset == "mt" else SETS[1:], args.smoke)
