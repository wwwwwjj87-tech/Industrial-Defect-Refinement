"""Recompute supplementary tables S8, S12, and S13, writing into generated/ only."""

import csv
import subprocess
import sys
from pathlib import Path
import numpy as np
from evaluation.metrics import ROOT, read, compare, check


def bootstrap(dest):
    # Preserve the saved image order and one continuous RNG stream across contrasts.
    rng = np.random.default_rng(43)
    rows = []
    refs = read("data/KSDD2_paired.csv")
    check(len(refs) == 14, "S8 contrast count")
    for ref in refs:
        groups = []
        for tag in [ref["method"], ref["reference"]]:
            groups.append(
                {
                    r["id"]: float(r["dice"])
                    for r in read(f"results/ksdd2/{tag}.csv")
                    if int(r["gt"]) and (ref["subset"] == "all" or r["small"] == "True")
                }
            )
        a, b = groups
        check(
            a.keys() == b.keys() and len(a) == (110 if ref["subset"] == "all" else 25),
            "S8 matching",
        )
        delta = np.array([a[i] - b[i] for i in a])
        samples = rng.choice(delta, (20000, len(delta))).mean(axis=1)
        lo, hi = np.percentile(samples, [2.5, 97.5])
        row = dict(
            ref,
            delta_Dice=delta.mean(),
            bootstrap_low=lo,
            bootstrap_high=hi,
            wins=sum(delta > 0),
            ties=sum(delta == 0),
            losses=sum(delta < 0),
        )
        for k in list(ref)[3:]:
            compare(row[k], ref[k], (ref["method"], ref["subset"], k))
        rows.append(row)
    with (dest / "KSDD2_paired.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(refs[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("S8: 14 contrasts verified.")


def main():
    dest = ROOT / "generated" / "statistics"
    dest.mkdir(parents=True, exist_ok=True)
    bootstrap(dest)
    subprocess.run([sys.executable, "-B", str(ROOT / "evaluation/area_groups.py")], check=True)
    for n in ("S12_area_bootstrap.csv", "S13_alarm_groups.csv", "S13_small_defects.csv"):
        original, computed = read("data/" + n), read(dest / n)
        check(len(original) == len(computed), n)
        for a, b in zip(original, computed):
            check(a.keys() == b.keys(), n)
            for k in a:
                if a[k] != b[k]:
                    compare(a[k], b[k], (n, k))
    print("S12 and both parts of S13 verified.")


if __name__ == "__main__":
    main()
