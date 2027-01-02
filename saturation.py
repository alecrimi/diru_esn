"""Measure how input standardization affects tanh saturation in fixed reservoirs."""

from bench import *

rows = []
for seed in range(10):
    X, _, V, _ = lorenz(seed)
    for n in (64, 160):
        t.manual_seed(seed)
        model = Cell(3, 3, f"E_{n}_0.9_0.1")
        for scaled in (False, True):
            x = (V - X.mean((0, 1))) / X.std((0, 1)) if scaled else V
            h = t.zeros(len(V), n)
            fractions = []
            for v in x.unbind(1):
                h = t.tanh(v @ model.U + h @ model.W + model.b)
                fractions.append((h.abs() > 0.99).float().mean().item())
            rows.append(
                dict(seed=seed, width=n, scaled=scaled, saturation=np.mean(fractions))
            )
df = pd.DataFrame(rows)
df.to_csv("lorenz_saturation.csv", index=False)
print(df.groupby(["width", "scaled"]).saturation.mean())
