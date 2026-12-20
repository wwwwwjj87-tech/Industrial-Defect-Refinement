"""Stratified workpiece bootstrap of KSDD1 Dice gains (main table)."""

import numpy as np
from evaluation.metrics import read, check
from check_controls import save


def main():
    rows = read("results/controls/observations.csv")
    groups = [{} for _ in range(3)]
    for r in rows:
        if r["dataset"] != "KSDD1" or r["model"] not in ("r0_prim", "r1_prim"):
            continue
        group = groups[int(r["fold"])].setdefault(r["id"].split("_")[0], np.zeros(4))
        if not int(r["gt"]):
            continue
        count = int(r["model"] == "r1_prim")
        score = (2 * count - 1) * float(r["dice"])
        group[:2] += [count, score]
        if int(r["small"]):
            group[2:] += [count, score]
    check([len(g) for g in groups] == [17, 17, 16], "fold sizes")
    rng = np.random.default_rng(20261127)
    draws = np.zeros((10000, 4))
    total = np.zeros(4)
    for g in groups:
        m = np.stack(list(g.values()))
        n = len(g)
        draws += rng.multinomial(n, np.full(n, 1 / n), size=len(draws)) @ m
        total += m.sum(0)
    rows = []
    for j, key in [(0, "all"), (2, "small")]:
        x = draws[draws[:, j] > 0]
        lo, hi = np.percentile(x[:, j + 1] / x[:, j], [2.5, 97.5])
        rows.append(
            dict(
                subset=key,
                n=int(total[j]),
                gain=total[j + 1] / total[j],
                low=lo,
                high=hi,
                valid=len(x),
            )
        )
        print(rows[-1])
    save("workpiece_ci.csv", rows)


if __name__ == "__main__":
    main()
