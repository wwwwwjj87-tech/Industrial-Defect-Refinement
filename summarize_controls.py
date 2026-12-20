"""Pool newly generated auxiliary CSVs. Never mix these with archived results."""

import argparse, csv, json
from pathlib import Path
from statistics import mean, stdev
from check_controls import save, ROOT


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=["smoke", "full"], required=True)
    mode = cli.parse_args().mode
    folders = ROOT / "generated" / "controls"

    def current(ds, i):
        ref = folders / ds / mode / f"fold{i}" / "location.json"
        path = ROOT / json.loads(ref.read_text())["relative"]
        info = json.loads((path / "source.json").read_text())
        if info["dataset"] != ds or info["fold"] != i or info["smoke"] != (mode == "smoke"):
            raise ValueError(ref)
        return path

    result = []
    for ds, count in [("mt", 1), ("ksdd1", 3)]:
        paths = [current(ds, i) for i in range(count)]
        names = sorted(
            set.intersection(
                *[
                    {f.stem for f in path.glob("*.csv") if (path / (f.stem + ".json")).exists()}
                    for path in paths
                ]
            )
        )
        for name in names:
            rows = []
            for path in paths:
                with (path / (name + ".csv")).open(newline="") as f:
                    rows.extend(csv.DictReader(f))
            pos = [r for r in rows if int(r["gt"])]
            if mode == "full":
                size = 217 if name == "PNI_dev" else 271 if ds == "mt" else 399
                if len(rows) != size or len({r["id"] for r in rows}) != size:
                    raise ValueError(name)

            def score(seq):
                return mean(float(r["dice"]) for r in seq) if seq else ""

            result.append(
                dict(
                    dataset=ds,
                    model=name,
                    subset="dev" if mode == "smoke" or name == "PNI_dev" else "test",
                    n=len(pos),
                    dice=score(pos),
                    small=score([r for r in pos if r["small"] == "True"]),
                    conditional=score([r for r in pos if r["alarm"] == "True"]),
                    mape=mean(float(r["ape_pct"]) for r in pos),
                )
            )
    save(f"new_controls_{mode}.csv", result)
    seeds = []
    for head in ["R1", "Tiny", "paired_R1", "paired_Unit"]:
        for key in ["dice", "small"]:
            vals = [
                r[key]
                for r in result
                if r["dataset"] == "mt" and r["model"] in [f"{head}_{i}" for i in (43, 44, 45)]
            ]
            if len(vals) == 3 and "" not in vals:
                seeds.append(dict(model=head, metric=key, mean=mean(vals), sample_sd=stdev(vals)))
    if seeds:
        save(f"new_seeds_{mode}.csv", seeds)
    print(mode, len(result), "summaries in generated/")


if __name__ == "__main__":
    main()
