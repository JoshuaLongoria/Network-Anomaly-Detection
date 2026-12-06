"""
plotting.py — figures for the GAN results.

Reads:
  results/gan_scores.csv    columns: label, attack, score
  results/gan_history.csv   columns: epoch, auroc, auprc, D(x), d_loss

Writes PNGs to results/:
  drift.png            AUROC / AUPRC per epoch (the discriminator-drift figure)
  score_hist.png       score distributions, normal vs attack, + threshold line
  roc_pr.png           ROC and precision-recall curves
  detection_by_attack.png   detection rate per attack type at 5% false-alarm

Also prints the detection-rate table (the success-criterion numbers).

Run:
    python src/plotting.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve

FPR_TARGET = 0.05            # flag 5% of normal traffic -> sets the threshold


def load_scores(model, dataset):
    return pd.read_csv(f"results/{model}_{dataset}_scores.csv")


def load_history(model, dataset):
    p = Path(f"results/{model}_{dataset}_history.csv")
    if p.exists():
        h = pd.read_csv(p)
        if {"auroc", "auprc"}.issubset(h.columns):
            return h
    return None


def threshold_at_fpr(scores, labels, fpr=FPR_TARGET):
    """Score cutoff that flags `fpr` of normal traffic (95th percentile)."""
    normal = scores[labels == 0]
    return np.quantile(normal, 1 - fpr)


# ----------------------------------------------------------------------
def plot_drift(h, tag):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(h["epoch"], h["auroc"], label="AUROC", marker="o", ms=3)
    ax.plot(h["epoch"], h["auprc"], label="AUPRC", marker="s", ms=3)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"AUROC / AUPRC over training ({tag})")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"results/{tag}_drift.png", dpi=150)
    print(f"wrote results/{tag}_drift.png")


def plot_hist(s, thr, tag):
    fig, ax = plt.subplots(figsize=(7, 4))
    normal = s.loc[s.label == 0, "score"]
    attack = s.loc[s.label == 1, "score"]
    bins = np.linspace(s.score.min(), s.score.max(), 60)
    ax.hist(normal, bins=bins, alpha=0.6, density=True, label="normal")
    ax.hist(attack, bins=bins, alpha=0.6, density=True, label="attack")
    ax.axvline(thr, color="k", ls="--", lw=1, label=f"threshold (5% FPR)")
    ax.set_xlabel("anomaly score  (1 - D(x))"); ax.set_ylabel("density")
    ax.set_title(f"Score distributions ({tag})")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"results/{tag}_score_hist.png", dpi=150)
    print(f"wrote results/{tag}_score_hist.png")


def plot_roc_pr(s, tag):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    fpr, tpr, _ = roc_curve(s.label, s.score)
    a1.plot(fpr, tpr); a1.plot([0, 1], [0, 1], "k--", lw=1)
    a1.set_xlabel("False alarm rate"); a1.set_ylabel("Detection rate")
    a1.set_title("ROC"); a1.grid(alpha=0.3)

    prec, rec, _ = precision_recall_curve(s.label, s.score)
    base = s.label.mean()
    a2.plot(rec, prec); a2.axhline(base, color="k", ls="--", lw=1,
                                   label=f"chance ({base:.3f})")
    a2.set_xlabel("Recall"); a2.set_ylabel("Precision")
    a2.set_title("Precision-Recall"); a2.legend(); a2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"results/{tag}_roc_pr.png", dpi=150)
    print(f"wrote results/{tag}_roc_pr.png")


def detection_by_attack(s, thr, tag):
    """Fraction of each attack type flagged at the 5% FPR threshold."""
    flagged = s.score >= thr
    rows = []
    for name, grp in s[s.label == 1].groupby("attack"):
        rows.append((name, len(grp), (grp.score >= thr).mean()))
    rows.sort(key=lambda r: r[2], reverse=True)

    print("\nDetection rate at 5% false-alarm rate")
    print(f"  (threshold = {thr:.3f}, "
          f"actual FPR = {(flagged & (s.label == 0)).sum() / (s.label == 0).sum():.3f})")
    for name, n, rate in rows:
        print(f"    {name:<16} {rate:6.1%}   ({n:,} rows)")

    fig, ax = plt.subplots(figsize=(7, 4))
    names = [r[0] for r in rows]
    rates = [r[2] for r in rows]
    ax.bar(names, rates)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Detection rate")
    ax.set_title("Detection by attack type (5% false-alarm rate)")
    ax.tick_params(axis="x", rotation=30)
    for i, r in enumerate(rates):
        ax.text(i, r + 0.02, f"{r:.0%}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(f"results/{tag}_detection_by_attack.png", dpi=150)
    print(f"wrote results/{tag}_detection_by_attack.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gan", help="gan or vae")
    ap.add_argument("--dataset", default="conn", help="conn, dns, unsw, ...")
    args = ap.parse_args()
    tag = f"{args.model}_{args.dataset}"      # used in output filenames + titles

    s = load_scores(args.model, args.dataset)
    h = load_history(args.model, args.dataset)
    thr = threshold_at_fpr(s.score.to_numpy(), s.label.to_numpy())
    if h is not None:
        plot_drift(h, tag)
    else:
        print("no per-epoch history with auroc/auprc — skipping drift plot")
    plot_hist(s, thr, tag)
    plot_roc_pr(s, tag)
    if "attack" in s.columns:
        detection_by_attack(s, thr, tag)
    else:
        print("\nNo 'attack' column in the scores file.")


if __name__ == "__main__":
    main()
