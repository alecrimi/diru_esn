"""Generate Lorenz summaries, paired uncertainty, tables and vector graphics."""

from pathlib import Path
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path("../paper")


def collect(base, count):
    df = pd.concat(pd.read_csv(f"{base}{i}.csv") for i in range(10))
    assert len(df) == count * 10 and df.groupby("seed").size().eq(count).all()
    return df


L = pd.concat([collect("L", 43), pd.read_csv("controls.csv")])
L["effective"] = L.trainable - [
    4096 - 4096 // int(m[-1]) if m.startswith("block") else 0 for m in L.model
]
L["KiB"] = L.bytes / 1024
g = L.groupby("model")
A = g[["mse", "effective", "KiB"]].mean()
A["sd"] = g.mse.std()
A[["seconds", "ms"]] = g[["seconds", "ms"]].median()
A.to_csv("mse_summary.csv")
ref = collect("reference", 80).groupby("seed").val_loss.agg(["min", "last"])
ref.to_csv("reference_summary.csv")
print("reference", ref.mean(), "persistence", L[L.model == "D4"].persistence.mean())
names = [
    "D4",
    "noGate",
    "noMod",
    "neither",
    "block2",
    "block4",
    "block8",
    "Frozen",
    "E_64_0.9_0.1",
    "E_160_0.9_0.1",
    "ZE_64_0.9_0.1",
    "ZE_144_0.9_0.1",
    "ZE_160_0.9_0.1",
]
labels = [
    "Full DIRU",
    "No local gate",
    "No global gate",
    "Neither gate",
    "2 blocks",
    "4 blocks",
    "8 blocks",
    "Frozen DIRU",
    "ESN 64",
    "ESN 160",
    "Scaled ESN 64",
    "Scaled ESN 144",
    "Scaled ESN 160",
]
print(A.loc[names].round(5).to_string())
with open(P / "mse.tex", "w") as f:
    for m, label in zip(names, labels):
        r = A.loc[m]
        print(
            f"{label} & {r.mse:.3g} & {r.sd:.2g} & {r.effective:.0f} & {r.KiB:.1f} & {r.seconds:.3g} & {r.ms:.2f}"
            + r" \\",
            file=f,
        )
H = pd.concat([collect("test", 12), collect("lstm", 2)])
assert not H.duplicated(["seed", "d", "model"]).any() and np.isfinite(H.test).all()
H["KiB"] = H.bytes / 1024
g = H.groupby(["d", "model"])
B = g[["test", "shuffled", "last", "trainable", "KiB"]].mean()
B["sd"] = g.test.std()
B[["search_s", "ms"]] = g[["search_s", "ms"]].median()
B.to_csv("holdout_summary.csv")
print(B.to_string())
rng = np.random.default_rng(2027)
idx = rng.integers(10, size=(20000, 10))
pairs = []


def paired(df, task, col):
    v = df.pivot(index="seed", columns="model", values=col)
    assert v.shape[0] == 10 and not v.isna().any().any()
    for m in v:
        change = (v[m] - v.D4).to_numpy()
        lo, hi = np.quantile(change[idx].mean(1), [0.025, 0.975])
        pairs.append(
            dict(
                task=task,
                model=m,
                change=change.mean(),
                lo=lo,
                hi=hi,
                wins=(change < 0).sum(),
            )
        )


paired(L, "raw", "mse")
models = ["linear", "cubic", "D4", "block4", "LSTM64", "ESN64", "ESN144"]
pretty = ["Linear", "Cubic", "Full DIRU", "4 blocks", "LSTM 64", "ESN 64", "ESN 144"]
with open(P / "held.tex", "w") as f:
    for d, tag in [(3, "All coordinates"), (1, "Only $x$")]:
        paired(H[H.d == d], str(d), "test")
        print(r"\multicolumn{7}{l}{\emph{" + tag + r"}}\\", file=f)
        for m, label in zip(models, pretty):
            r = B.loc[(d, m)]
            print(
                f"{label} & {r.test:.3g} & {r.sd:.2g} & {r.shuffled:.3g} & {r['last']:.3g} & {r.search_s:.3g} & {r.ms:.3g}"
                + r" \\",
                file=f,
            )
pairs = pd.DataFrame(pairs)
pairs.to_csv("paired.csv", index=False)
print(
    pairs[
        pairs.model.isin(["ESN64", "ESN144", "block4", "noGate", "noMod", "neither"])
    ].to_string()
)
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#64717e",
        "axes.labelcolor": "#1d3345",
    }
)
fig, axes = plt.subplots(1, 3, figsize=(9, 3.3), layout="constrained", sharey=True)
for ax, c, title in zip(
    axes, ["seconds", "ms", "KiB"], ["Fit (s)", "One window (ms)", "Model (KiB)"]
):
    for m, r in A.iterrows():
        color, marker, z = (
            ("#227994", "o", 2)
            if m.startswith("E")
            else ("#7854ab", "D", 3)
            if m.startswith("Z")
            else ("#ba542a", "^", 4)
        )
        if m == "Frozen":
            color, marker = "#344352", "s"
        if m == "D4":
            color, marker, z = "#c02936", "*", 6
        ax.scatter(
            r[c],
            r.mse,
            s=120 if m == "D4" else 36,
            color=color,
            marker=marker,
            zorder=z,
            edgecolor="white",
            linewidth=0.45,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(title)
    ax.grid(alpha=0.22)
axes[0].set_ylabel("Mean validation MSE")
fig.savefig(P / "cost.pdf")
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained", sharey=True)
for ax, d in zip(axes, [3, 1]):
    for j, m in enumerate(models):
        s = H[(H.d == d) & (H.model == m)]
        ax.scatter(
            s.test, j + np.linspace(-0.15, 0.15, 10), s=11, alpha=0.72, color="#24748d"
        )
        ax.scatter(s.test.mean(), j, s=40, marker="D", color="#bf4e29")
    ax.set_xscale("log")
    ax.set_yticks(range(len(pretty)), pretty)
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlabel("Test MSE")
    ax.set_title("All coordinates" if d == 3 else "Only x observed")
axes[0].invert_yaxis()
fig.savefig(P / "holdout.pdf")
fig, axes = plt.subplots(1, 3, figsize=(8, 2.8), layout="constrained", sharey=True)
for ax, p, tag in zip(axes, [0.1, 0.5, 1.0], ["10%", "50%", "100%"]):
    for rho, col in zip([0.3, 0.9, 1.2], ["#227994", "#bd542a", "#6f4a9e"]):
        ns = [32, 64, 128, 160]
        ax.plot(
            ns,
            [A.loc[f"E_{n}_{rho}_{p}", "mse"] for n in ns],
            marker="o",
            ms=4,
            color=col,
            label=str(rho),
        )
    ax.set_xticks(ns)
    ax.set_xlabel("Reservoir width")
    ax.set_title(tag + " connectivity")
    ax.grid(alpha=0.2)
axes[0].set_ylabel("Mean validation MSE")
axes[2].legend(title="Radius", frameon=False)
fig.savefig(P / "grid.pdf")
C = pd.concat(pd.read_csv(f"confirm{i}.csv") for i in range(10, 20))
C = pd.concat([C] + [pd.read_csv(f"lstm{i}.csv") for i in range(10, 20)])
assert C.shape[0] == 60 and not C.duplicated(["model", "seed"]).any()
pairs = pairs.to_dict("records")
paired(C, "confirmation", "test")
pd.DataFrame(pairs).to_csv("paired.csv", index=False)
S = C.groupby("model").agg(
    mse=("test", "mean"),
    sd=("test", "std"),
    fit=("search_s", "median"),
    ms=("ms", "median"),
    params=("trainable", "first"),
    size=("bytes", "first"),
)
S.to_csv("confirmation_summary.csv")
print(S.to_string(), pd.DataFrame(pairs).tail().to_string())
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained", sharey=True)
with open(P / "confirmation.tex", "w") as f:
    for m, label in zip(
        ["D4", "LSTM64", "E64_1.0", "E64_0.2", "E144_1.0", "E144_0.2"],
        ["Full DIRU", "LSTM 64", "ESN 64", "Leaky 64", "ESN 144", "Leaky 144"],
    ):
        r = S.loc[m]
        print(
            f"{label} & {r.mse:.3g} & {r.sd:.2g} & {r.params:.0f} & {r['size'] / 1024:.1f} & {r.fit:.3g} & {r.ms:.2f}"
            + r" \\",
            file=f,
        )
for width, ax in zip((64, 144), axes):
    p = C.pivot(index="seed", columns="model", values="test")[
        ["D4", "LSTM64", f"E{width}_1.0", f"E{width}_0.2"]
    ]
    for row in p.to_numpy():
        ax.plot([0, 1, 2, 3], row, color="#6b95a9", alpha=0.6, lw=0.9, marker="o", ms=3)
    ax.plot([0, 1, 2, 3], p.mean(), color="#c14c25", lw=2, marker="D", ms=5)
    ax.set_xticks([0, 1, 2, 3], ["DIRU", "LSTM", "ESN", "Leaky ESN"])
    ax.set_yscale("log")
    ax.set_title(f"{width}-unit reservoir")
    ax.grid(axis="y", alpha=0.2)
axes[0].set_ylabel("Test MSE, x only")
fig.savefig(P / "confirm.pdf")
