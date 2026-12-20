"""Audit archived observations without importing PyTorch or downloading weights."""

from collections import defaultdict
from statistics import mean, stdev
from math import isclose
import csv
from evaluation.metrics import ROOT, read, check


def save(name, rows):
    path = ROOT / "generated" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    groups = defaultdict(list)
    seen = set()
    gates = {}
    for r in read("results/controls/observations.csv"):
        key = r["dataset"], r["split"], r["model"], r["seed"]
        image = r["dataset"], r["split"], r["fold"], r["id"]
        check((key, image) not in seen, image)
        seen.add((key, image))
        gt = int(r["gt"])
        small = int(r["small"])
        alarm = int(r["alarm"])
        check(gates.setdefault(image, (gt, small, alarm)) == (gt, small, alarm), image)
        pred = int(r["pred"]) if r["pred"] else None
        check(alarm or pred in (0, None), image)
        if gt and r["fp"]:
            tp = pred - int(r["fp"])
            check(
                0 <= tp <= min(gt, pred)
                and isclose(2 * tp / (gt + pred), float(r["dice"]), abs_tol=1e-7),
                image,
            )
        groups[key].append(r)
    table = []
    repeated = defaultdict(list)
    for (dataset, split, model, seed), rows in groups.items():
        pos = [r for r in rows if int(r["gt"])]
        small = [r for r in pos if int(r["small"])]
        neg = [r for r in rows if not int(r["gt"])]
        expected = (217, 63) if split == "dev" else (271, 79) if dataset == "MT" else (399, 52)
        check((len(rows), len(pos)) == expected, model)
        row = dict(
            dataset=dataset,
            split=split,
            model=model,
            seed=seed,
            n=len(pos),
            small_n=len(small),
            dice=mean(float(r["dice"]) for r in pos),
            small=mean(float(r["dice"]) for r in small),
            over2=(
                sum(int(r["pred"]) > 2 * int(r["gt"]) for r in small)
                if all(r["pred"] for r in small)
                else ""
            ),
            bg_fp=sum(int(r["fp"]) for r in pos) if all(r["fp"] for r in pos) else "",
            normal_masks=(
                sum(int(r["pred"]) > 0 for r in neg) if all(r["pred"] for r in neg) else ""
            ),
            normal_pixels=sum(int(r["pred"]) for r in neg) if all(r["pred"] for r in neg) else "",
        )
        table.append(row)
        if dataset == "MT":
            repeated[model].append(row)
        print(f"{dataset:6} {split:4} {model:25} {seed} {row['dice']:.4f} {row['small']:.4f}")
    check(len(seen) == 13549 and len(table) == 45, "coverage")
    save("control_scores.csv", table)
    aggregate = []
    for model, rows in repeated.items():
        if len(rows) == 1:
            continue
        check({r["seed"] for r in rows} == {"43", "44", "45"}, model)
        for field in ("dice", "small", "over2", "bg_fp", "normal_masks", "normal_pixels"):
            values = [r[field] for r in rows]
            if "" not in values:
                aggregate.append(
                    dict(model=model, metric=field, mean=mean(values), sample_sd=stdev(values))
                )
    save("control_seeds.csv", aggregate)
    print(f"Verified {len(seen)} rows across {len(table)} groups.")


if __name__ == "__main__":
    main()
