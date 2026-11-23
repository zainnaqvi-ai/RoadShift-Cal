"""Regenerate publication figures from saved metrics and the native training log."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".local/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiment import RESULTS, load_json

FIG = RESULTS / "figures"
BLUE, ORANGE, GREY = "#225c86", "#a7471e", "#64717a"


def training_curve():
    data = pd.read_csv(RESULTS / "training/run/results.csv")
    best = load_json(RESULTS / "training/training.json")["best_epoch"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, suffix, title in zip(axes.flat[:3], ["box_loss","cls_loss","dfl_loss"],
                                ["Box regression loss","Classification loss","Distribution focal loss"]):
        ax.plot(data.epoch, data["train/"+suffix], "o-", color=BLUE, label="Training")
        ax.plot(data.epoch, data["val/"+suffix], "s--", color=ORANGE, label="Validation")
        ax.set_title(title, loc="left")
    ax = axes.flat[3]
    for col, label, color in [("metrics/mAP50(B)", "mAP50", BLUE), ("metrics/mAP50-95(B)", "mAP50–95", ORANGE)]:
        ax.plot(data.epoch, data[col], "o-", color=color, label=label)
    ax.set_title("Japanese validation AP", loc="left")
    for ax in axes.flat:
        ax.axvline(best, lw=1, color=GREY, ls=":", label="Selected epoch")
        ax.set(xlabel="Epoch", xticks=data.epoch)
        ax.legend(fontsize=8)
    fig.savefig(FIG / "training-curves.png", dpi=190)
    plt.close(fig)


def reliability(domains, k):
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 4.5), height_ratios=[3,1],
                             sharex="col", layout="constrained")
    for col, (domain, data) in enumerate(domains.items()):
        ax, bar = axes[:, col]
        ax.plot([0,1], [0,1], ls=":", color=GREY, lw=1, label="Ideal")
        for method, label, color, marker, offset in [("raw","Raw",BLUE,"o",-.18),("platt","Platt",ORANGE,"s",.18)]:
            bins = data["bins"][method][str(k)]
            nonempty = [r for r in bins if r["n"]]
            ax.plot([r["mean_confidence"] for r in nonempty], [r["fraction_tp"] for r in nonempty],
                    marker=marker, linestyle="none", color=color, label=label, markersize=4.5)
            bar.bar((np.arange(k)+.5+offset)/k, [r["n"] for r in bins], width=.34/k, color=color)
        ax.set_title(f"{domain.split('_')[0].title()}  ·  {data['operating_detections']} detections", loc="left")
        ax.set(xlim=(0,1), ylim=(-.02,1.02), yticks=np.arange(0,1.01,.25))
        bar.set_xlabel("Detection confidence")
        if col == 0:
            ax.set_ylabel("Fraction matched")
            bar.set_ylabel("Count")
            ax.legend(loc="upper left", fontsize=8)
    fig.savefig(FIG / f"reliability-{k}.png", dpi=220)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False,
                         "axes.labelcolor":"#263844", "axes.titleweight":"bold", "font.size":9})
    training_curve()
    domains = load_json(RESULTS / "metrics.json")["domains"]
    for k in (10, 5):
        reliability(domains, k)


if __name__ == "__main__":
    main()
