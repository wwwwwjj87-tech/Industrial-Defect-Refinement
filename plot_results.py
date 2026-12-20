"""Generate inspection plots from saved data. These are not the typeset artwork."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluation.metrics import ROOT, read, summarize


def main():
    dest = ROOT / "generated"
    dest.mkdir(exist_ok=True)
    rows = summarize()
    colors = ["#64748b", "#087e74", "#c3581d"]
    models = ["None", "R1 CNN", "Tiny U-Net"]
    fig, axes = plt.subplots(3, 2, figsize=(9, 9), sharey=True, layout="constrained")
    for pair, dataset in zip(axes, ["MT", "KSDD1", "KSDD2"]):
        for ax, metric in zip(pair, ["dice", "conditional"]):
            for j, det in enumerate(["SuperSimpleNet", "PatchCore"]):
                sub = [
                    r
                    for r in rows
                    if r["dataset"] == dataset and r["subset"] == "all" and r["detector"] == det
                ]
                for k, m in enumerate(models):
                    row = next(r for r in sub if r["refiner"] == m)
                    bars = ax.bar(
                        j + (k - 1) * 0.25,
                        row[metric],
                        0.23,
                        color=colors[k],
                        label=m if not j else None,
                    )
                    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
            ax.set(ylim=(0, 1), xticks=[0, 1], xticklabels=["SuperSimpleNet", "PatchCore"])
            ax.spines[["top", "right"]].set_visible(False)
        pair[0].set_ylabel(dataset + "   Mean Dice")
    axes[0, 0].set_title("All defect images")
    axes[0, 1].set_title("Alarmed defect images")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 1)
    )
    fig.savefig(dest / "dice.png", dpi=170, bbox_inches="tight")
    grid = read("data/S5_grid.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, ds in zip(axes.flat, ["mt", "ksdd1_f0", "ksdd1_f1", "ksdd1_f2"]):
        for m, c, marker in [("R0", "#16488B", "s"), ("R1", "#D65300", "o")]:
            a = sorted(
                (float(r["tau_pix"]), float(r["dice_positive"]))
                for r in grid
                if r["dataset"] == ds and r["model"] == ("R1_ref" if m == "R1" else m)
            )
            assert len(a) == 8, (ds, m)
            ax.plot(*zip(*a), color=c, marker=marker, label=m)
        ax.axvline(0.60, ls=":", color="grey")
        ax.set(title=ds, ylim=(-0.03, 1), xlabel="Pixel threshold", ylabel="Dev Dice")
    axes[0, 0].legend()
    fig.savefig(dest / "thresholds.png", dpi=170)
    print("Wrote dice.png and thresholds.png to", dest)


if __name__ == "__main__":
    main()
