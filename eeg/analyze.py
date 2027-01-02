"""Summarize all folds. Resample whole infants, preserving paired scores."""

import numpy as np, pandas as pd
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
)

P = Path("../../paper")
names = ["DIRU", "LSTM", "ESN", "Leaky"]


def collect(tag):
    return pd.concat(
        [pd.read_csv(f"aligned/{tag}{i}.csv") for i in range(1, 80)], ignore_index=True
    )


scores = collect("scores")
cost = collect("cost")
y = scores.label.to_numpy()
assert (
    len(scores) == 6083
    and len(cost) == 316
    and not scores.duplicated(["infant", "start_sample"]).any()
)
assert np.isfinite(scores[names]).all().all()
if Path("features.npz").exists():
    assert np.array_equal(y, np.load("features.npz")["aligned"].ravel())
else:
    # The public archive carries fold scores and per-infant counts, no signal cache.
    counts = pd.read_csv("labels.csv").set_index("recording").aligned.sort_index()
    assert np.array_equal(scores.infant, np.repeat(counts.index.to_numpy(), 77))
    assert np.array_equal(scores.groupby("infant").label.sum(), counts)
for k, s in cost.groupby("infant"):
    assert set(s.model) == set(names) and s.validation_ids.nunique() == 1
    val = set(map(int, s.validation_ids.iloc[0].split()))
    assert k not in val and len(val) == 8
    test_count = scores.loc[scores.infant == k, "label"].sum()
    assert s.validation_positive.eq(
        scores.loc[scores.infant.isin(val), "label"].sum()
    ).all()
    assert (s.fit_positive + s.validation_positive + test_count).eq(y.sum()).all()
scores.to_csv("predictions.csv", index=False)
cost.to_csv("costs.csv", index=False)
print(
    "folds without validation positives",
    sum(cost.groupby("infant").validation_positive.first() == 0),
)


# Pairwise concordance of positive windows from i vs negative windows from j.
# Matrix product reproduces pooled AUROC for any cluster multiplicities.
def concordance(s):
    out = np.zeros((79, 79))
    for j in range(79):
        b = np.sort(s[(y == 0) & (group == j)])
        q = s[y == 1]
        weights = (np.searchsorted(b, q, "left") + np.searchsorted(b, q, "right")) * 0.5
        out[:, j] = np.bincount(group[y == 1], weights, minlength=79)
    return out


group = scores.infant.to_numpy() - 1
p = np.bincount(group, weights=y)
w = np.random.default_rng(2027).multinomial(79, np.full(79, 1 / 79), size=10000)
denom = (w @ p) * (w @ (77 - p))
w = w[denom > 0]
denom = denom[denom > 0]
dist = {}
summary = []
within = []
fig, axes = plt.subplots(1, 2, figsize=(8, 3.35), layout="constrained")
axes[0].plot([0, 1], [0, 1], "--", lw=1, c="grey")
axes[1].axhline(y.mean(), ls="--", lw=1, c="grey")
for m, color in zip(names, ["#b44628", "#006b78", "#8563af", "#233b62"]):
    s = scores[m].to_numpy()
    a = roc_auc_score(y, s)
    mat = concordance(s)
    assert abs(mat.sum() / y.sum() / (len(y) - y.sum()) - a) < 1e-10
    dist[m] = ((w @ mat) * w).sum(1) / denom
    lo, hi = np.quantile(dist[m], [0.025, 0.975])
    dlo, dhi = np.quantile(dist[m] - dist["DIRU"], [0.025, 0.975])
    for i in np.flatnonzero((p > 0) & (p < 77)):
        within.append(
            dict(model=m, infant=i + 1, auc=roc_auc_score(y[group == i], s[group == i]))
        )
    tn, fp, fn, tp = confusion_matrix(y, s > 0.5).ravel()
    c = cost[cost.model == m]
    summary.append(
        dict(
            model=m,
            auc=a,
            lo=lo,
            hi=hi,
            delta_lo=dlo,
            delta_hi=dhi,
            AP=average_precision_score(y, s),
            accuracy=(tp + tn) / len(y),
            sensitivity=tp / (tp + fn),
            specificity=tn / (tn + fp),
            F1=2 * tp / (2 * tp + fn + fp),
            tn=tn,
            fp=fp,
            fn=fn,
            tp=tp,
            trainable=c.trainable.iloc[0],
            KiB=c.bytes.iloc[0] / 1024,
            fit_s=c.seconds.median(),
            total_fit_s=c.seconds.sum(),
            ms=c.ms.median(),
            epochs=c.epochs.median(),
            macro_auc=np.mean([r["auc"] for r in within if r["model"] == m]),
        )
    )
    fpr, tpr, _ = roc_curve(y, s)
    prec, rec, _ = precision_recall_curve(y, s)
    axes[0].plot(
        fpr, tpr, color=color, label=m if m != "Leaky" else "Leaky ESN", lw=1.5
    )
    axes[1].plot(rec, prec, color=color, lw=1.3)
for ax, xlab, ylab in zip(
    axes, ["False positive rate", "Recall"], ["True positive rate", "Precision"]
):
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel=xlab, ylabel=ylab)
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.savefig(P / "eeg_curves.pdf")
pd.DataFrame(within).to_csv("mixed_infants.csv", index=False)
df = pd.DataFrame(summary)
df.to_csv("summary.csv", index=False)
print(df.round(5).to_string(index=False))
for tag, cols in [
    ("performance", ["AP", "sensitivity", "specificity", "F1", "accuracy"]),
    ("cost", ["trainable", "KiB", "fit_s", "ms", "epochs"]),
]:
    with open(P / ("eeg_" + tag + ".tex"), "w") as f:
        for r in summary:
            cells = [r["model"] if r["model"] != "Leaky" else "Leaky ESN"]
            if tag == "performance":
                cells += [f"{r['auc']:.3f} [{r['lo']:.2f}, {r['hi']:.2f}]"]
            for field in cols:
                cells.append(
                    str(r[field])
                    if field == "trainable"
                    else (
                        "--"
                        if field == "epochs" and r[field] == 0
                        else format(r[field], ".3f" if tag == "performance" else ".3g")
                    )
                )
            print(" & ".join(cells) + chr(92) * 2, file=f)
