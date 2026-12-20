"""Open this file in PyCharm and click Run. No GPU, weights or network required."""

import csv
from evaluation.metrics import ROOT, summarize, check


def main():
    results = summarize()
    print(" Recomputed from saved counts | positive images only | MAPE in %")
    print(
        " Dataset  Detector         Refiner       Alarmed   Dice   Cond.  Small  MAPE%    Small MAPE%"
    )
    small = {
        (r["dataset"], r["detector"], r["refiner"]): r for r in results if r["subset"] == "small"
    }
    base = {
        (r["dataset"], r["detector"]): r
        for r in results
        if r["subset"] == "all" and r["refiner"] == "None"
    }
    gains = 0
    for r in results:
        if r["subset"] != "all":
            continue
        ds, det, head = r["dataset"], r["detector"], r["refiner"]
        sub = small[ds, det, head]
        ratio = f"{r['flagged']}/{r['n']}"
        print(
            f" {ds:8} {det:16} {head:13} {ratio:8}  {r['dice']:.4f} {r['conditional']:.4f} "
            f"{sub['dice']:.4f} {r['mape']:8.2f} {sub['mape']:10.2f}"
        )
        if head in ("R1 CNN", "Tiny U-Net"):
            ref = base[ds, det]
            gains += int(r["dice"] > ref["dice"] and r["mape"] < ref["mape"])
    check(len(base) == 6 and gains == 12, "expected all 12 paired improvements")
    out = ROOT / "generated" / "verified_results.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Verified {gains}/12 comparisons. See {out}")


if __name__ == "__main__":
    main()
