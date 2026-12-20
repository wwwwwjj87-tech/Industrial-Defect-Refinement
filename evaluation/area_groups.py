"""Reproduce Tables S12 and S13 from per-image data. Requires NumPy."""

from pathlib import Path
import csv
import numpy as np

folder = Path(__file__).resolve().parents[1] / "data"
output = folder.parent / "generated" / "statistics"
output.mkdir(parents=True, exist_ok=True)


def read(file):
    with (folder / file).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(file, header, rows):
    with (output / file).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


data = read("area_per_image.csv")
out = []
for ds, count in zip(("MT", "KSDD1", "KSDD2"), (19, 18, 25)):

    def subset(model):
        return {
            r["image"]: r
            for r in data
            if r["dataset"] == ds
            and r["detector"] == "SuperSimpleNet"
            and r["refiner"] == model
            and r["small"] == "True"
        }

    base, refined = subset("None"), subset("R1 CNN")
    assert len(base) == count and base.keys() == refined.keys()

    def ape(r):
        gt = int(r["gt"])
        value = 100 * abs(int(r["predicted"]) - gt) / gt
        assert abs(value - float(r["absolute_pct"])) < 1e-8
        return value

    assert all(
        (base[k]["gt"], base[k]["alarm"]) == (refined[k]["gt"], refined[k]["alarm"]) for k in base
    )
    diff = np.array([ape(base[k]) - ape(refined[k]) for k in base])
    rng = np.random.default_rng(43)
    if ds == "KSDD1":
        # Cluster by workpiece within each outer fold. Zero-count workpieces
        # have no small-defect images and remain in the resampling frame.
        num, den = 0, 0
        keys = np.array([k.split("_")[0] for k in base])
        for fold, n in enumerate([17, 17, 16]):
            groups = sorted(set(k for k in keys if k.startswith(str(fold) + "/")))
            size = np.zeros(n)
            total = np.zeros(n)
            for j, key in enumerate(groups):
                size[j] = np.sum(keys == key)
                total[j] = diff[keys == key].sum()
            assert size.sum() == [3, 8, 7][fold]
            idx = rng.integers(0, n, (20000, n))
            num += total[idx].sum(1)
            den += size[idx].sum(1)
        assert np.all(den > 0)
        boot = num / den
    else:
        boot = rng.choice(diff, (20000, count)).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    loo = (diff.sum() - diff) / (count - 1)
    out.append([ds, count, diff.mean(), lo, hi, loo.min(), loo.max(), list(base)[diff.argmax()]])
print(out)
save(
    "S12_area_bootstrap.csv",
    "dataset n reduction lower95 upper95 min_leave_one_out max_leave_one_out largest_gain_id",
    out,
)

runs = read("KSDD2_dice_inputs.csv")
scores = {
    k: {r["id"]: r for r in runs if r["run"] == k} for k in ("A1", "A2", "A3", "A4", "A5", "A6")
}
ref = scores["A1"]
assert len(ref) == 110
for k, g in scores.items():
    gate = scores["A1" if k in ("A1", "A2", "A3") else "A4"]
    assert g.keys() == ref.keys()
    for i, r in g.items():
        assert r["small"] == ref[i]["small"] and r["alarm"] == gate[i]["alarm"]
        assert r["alarm"] == "True" or float(r["dice"]) == 0
rows = []
for ssn, pc in [(True, True), (True, False), (False, True), (False, False)]:
    ids = [i for i in ref if ref[i]["alarm"] == str(ssn) and scores["A4"][i]["alarm"] == str(pc)]
    means = [np.mean([float(g[i]["dice"]) for i in ids]) if ids else "" for g in scores.values()]
    rows.append([ssn, pc, len(ids), sum(ref[i]["small"] == "True" for i in ids), *means])
print(rows)
save("S13_alarm_groups.csv", "SSN PC n small A1 A2 A3 A4 A5 A6", rows)

# Table S13 (continued). Use the same per-image IDs and frozen alarms.
# A1 = SuperSimpleNet direct, A2 = SuperSimpleNet with R1.
small_ids = [i for i in ref if ref[i]["small"] == "True"]
assert len(small_ids) == 25
small_rows = []
for label, ssn, pc in [
    ("Both", True, True),
    ("SSN only", True, False),
    ("PC only", False, True),
    ("Neither", False, False),
    ("All small-defect images", None, None),
]:
    ids = [
        i
        for i in small_ids
        if ssn is None or (ref[i]["alarm"] == str(ssn) and scores["A4"][i]["alarm"] == str(pc))
    ]
    if not ids:
        continue  # Empty groups have no mean and are omitted from the continuation.
    direct = np.array([float(ref[i]["dice"]) for i in ids])
    r1 = np.array([float(scores["A2"][i]["dice"]) for i in ids])
    # Compute paired differences before rounding, with equal weight per image.
    small_rows.append([label, len(ids), direct.mean(), r1.mean(), (r1 - direct).mean()])
assert sum(r[1] for r in small_rows[:-1]) == len(small_ids)
save(
    "S13_small_defects.csv",
    "alarm_pattern images direct_dice R1_dice R1_minus_direct",
    small_rows,
)
for label, n, direct, r1, change in small_rows:
    print(f"{label}: n={n}, direct={direct:.4f}, R1={r1:.4f}, change={change:+.4f}")
