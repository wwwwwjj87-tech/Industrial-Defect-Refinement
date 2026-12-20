"""Frozen MT and KSDD1 manifests. Never open test data during model selection."""

import csv
from pathlib import Path
from PIL import Image
from preprocessing import Sample, binary_mask

ROOT = Path(__file__).resolve().parents[1] / "datasets"
CANVAS = {"mt": (416, 640), "ksdd1": (1408, 512), "ksdd2": (640, 256)}


def manifest(dataset, fold):
    if dataset == "ksdd2":
        return ROOT / "ksdd2_split.json"
    if dataset == "mt":
        return ROOT / "magnetic_tile_split_seed42.csv"
    return ROOT / f"ksdd1_fold{fold}_split.csv"


def samples(data, dataset, fold, *, test=False, smoke=False):
    with manifest(dataset, fold).open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    mt = dataset == "mt"
    counts = (856, 217, 271) if mt else [(216, 48, 135), (216, 47, 136), (223, 48, 128)][fold]
    positives = (246, 63, 79) if mt else [(28, 6, 18), (28, 6, 18), (30, 6, 16)][fold]
    groups = {"train": [], "dev": [], "test": []}
    pieces = {}
    for r in records:
        k = "dev" if r["split"] == "val" else r["split"]
        if not mt:
            assert pieces.setdefault(r["workpiece"], k) == k, "Workpiece split leakage"
        groups[k].append(r)
    assert tuple(map(len, groups.values())) == counts
    assert len({r["image"] for r in records}) == sum(counts)
    result = {}
    for i, (k, rows) in enumerate(groups.items()):
        if (k == "test") != test:
            continue
        seq = []
        for row in rows:
            image, mask = [data / row[key] for key in ("image", "mask")]
            if not image.is_file():
                raise FileNotFoundError(image)
            with Image.open(mask) as label:
                positive = binary_mask(label).getbbox() is not None
            name = image.stem if mt else row["workpiece"] + "_" + image.stem
            seq.append(Sample(image, mask, positive, name))
        assert len({s.name for s in seq}) == len(rows)
        n = sum(s.is_positive for s in seq)
        assert n == positives[i], (dataset, fold, k, n, positives[i])
        if smoke:
            seq = [s for s in seq if s.is_positive][:2] + [s for s in seq if not s.is_positive][
                :2
            ]
        result[k] = seq
    return result


def pool(root, engine):
    """Pool held-out images, never average fold means."""
    rows = []
    for tag in engine.names:
        combined = []
        for fold in range(3):
            base = root / f"fold{fold}"
            assert engine.get(base / "DONE.json")["groups"] == 8
            with (base / tag / "per_image.csv").open(newline="") as f:
                for r in csv.DictReader(f):
                    for k in ("gt", "pred", "tp", "fp"):
                        r[k] = int(r[k])
                    for k in ("alarm", "small"):
                        r[k] = r[k] == "True"
                    for k in ("dice", "ape_pct"):
                        r[k] = float(r[k]) if r[k] else None
                    combined.append(r)
        assert len(combined) == len({r["id"] for r in combined}) == 399
        assert sum(r["gt"] > 0 for r in combined) == 52
        rows.append(dict(tag=tag, **engine.metrics(combined)))
    engine.table(root / "pooled.csv", rows)
