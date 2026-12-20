"""Offline checks for the JIM study. Only the Python standard library is needed."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from math import isclose

ROOT = Path(__file__).resolve().parents[1]
RUN = {
    "A1": ("SuperSimpleNet", "None"),
    "A2": ("SuperSimpleNet", "R1 CNN"),
    "A3": ("SuperSimpleNet", "Tiny U-Net"),
    "A4": ("PatchCore", "None"),
    "A5": ("PatchCore", "R1 CNN"),
    "A6": ("PatchCore", "Tiny U-Net"),
    "B1": ("SuperSimpleNet", "RGB-only"),
    "B2": ("SuperSimpleNet", "Coarse-only"),
}


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, label):
    if not condition:
        raise ValueError(f"Failed verification: {label}")


def compare(x, y, label):
    check(isclose(float(x), float(y), rel_tol=1e-8, abs_tol=1e-8), (label, x, y))


def summarize():
    # Key by dataset, detector, refiner and image. Never align by CSV row number.
    dice = {}
    for r in read("results/defect_per_image.csv"):
        key = r["dataset"], r["upstream"], r["refiner"], r["id"]
        check(key not in dice, key)
        dice[key] = r
    for tag, (det, head) in RUN.items():
        for r in read(f"results/ksdd2/{tag}.csv"):
            if int(r["gt"]) > 0:
                key = "KSDD2", det, head, r["id"]
                check(key not in dice, key)
                dice[key] = r
    gates, groups, seen = {}, defaultdict(list), set()
    for r in read("data/area_per_image.csv"):
        ds, det, head, image = (r[k] for k in ("dataset", "detector", "refiner", "image"))
        key = ds, det, head, image
        check(key not in seen, key)
        seen.add(key)
        row = dice[key]
        gt, pred = int(r["gt"]), int(r["predicted"])
        alarm, small = r["alarm"] == "True", r["small"] == "True"
        check(
            (int(row["gt"]), int(row["pred"]), row["small"], row["alarm"])
            == (gt, pred, r["small"], r["alarm"]),
            key,
        )
        check(gates.setdefault((ds, det, image), alarm) == alarm, key)
        check(gt > 0 and (alarm or pred == 0), key)
        overlap = 2 * (pred - int(row["fp"])) / (gt + pred)
        signed = 100 * (pred - gt) / gt
        compare(overlap, row["dice"], key)
        compare(signed, r["signed_pct"], key)
        compare(abs(signed), r["absolute_pct"], key)
        groups[ds, det, head].append((small, alarm, overlap, signed))
    check(seen == set(dice) and len(groups) == 20, "image coverage")
    refs = {
        (r["dataset"], r["detector"], r["refiner"], r["subset"]): r
        for r in read("data/area_summary.csv")
    }
    result = []
    for (ds, det, head), group in groups.items():
        for subset in ("all", "small"):
            rows = [r for r in group if subset == "all" or r[0]]
            flagged = [r[2] for r in rows if r[1]]
            n, m = len(rows), len(flagged)
            score = mean(r[2] for r in rows)
            cond = mean(flagged) if m else None
            miss = 1 - m / n
            loc = sum(1 - x for x in flagged) / n
            compare(score + miss + loc, 1, "Dice decomposition")
            errors = [abs(r[3]) for r in rows]
            ref = refs[ds, det, head, subset]
            compare(n, ref["n"], "sample count")
            compare(mean(errors), ref["mean_APE_pct"], "MAPE")
            compare(median(errors), ref["median_APE_pct"], "median")
            compare(median(r[3] for r in rows), ref["median_signed_pct"], "signed")
            result.append(
                dict(
                    dataset=ds,
                    detector=det,
                    refiner=head,
                    subset=subset,
                    n=n,
                    flagged=m,
                    dice=score,
                    conditional=cond,
                    mape=mean(errors),
                    missed_loss=miss,
                    localization_loss=loc,
                )
            )
    return result
