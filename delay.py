"""A short fixed history as an alternative to recurrent state."""

from holdout import *

rows = []
for seed in range(10):
    (X, Y), (V, Z), (T, Q) = dataset(seed)
    ym, ys = Y.mean(0), Y.std(0)
    mu, sd = X[:, :, 0].mean(), X[:, :, 0].std()
    Y = (Y - ym) / ys
    X, V, T = [(a[:, :, 0] - mu) / sd for a in (X, V, T)]
    perm = t.randperm(49, generator=t.Generator().manual_seed(seed + 500))
    for lag in (1, 5, 10):
        cols = [-1 - 2 * lag, -1 - lag, -1]

        def f(a):
            return polynomial(a[:, None, cols])

        start = clock()
        H, HV = f(X), f(V)
        best = np.inf
        for lam in (1e-6, 1e-3, 0.1):
            W, b = ridge(H, Y, lam)
            val = float((((HV @ W + b) * ys + ym - Z) ** 2).mean())
            if val < best:
                best, w, c, penalty = val, W, b, lam
        search = clock() - start

        def predict(a):
            return f(a) @ w + c

        def err(a):
            return float(((predict(a) * ys + ym - Q) ** 2).mean())

        test = err(T)
        shuffled = err(T[:, t.cat([perm, t.tensor([49])])])
        times = []
        for _ in range(22):
            start = clock()
            predict(T[:1])
            times.append(1000 * (clock() - start))
        rows.append(
            dict(
                seed=seed,
                lag=lag,
                penalty=penalty,
                val=best,
                test=test,
                shuffled=shuffled,
                search_s=search,
                ms=np.median(times[1:]),
            )
        )
df = pd.DataFrame(rows)
df.to_csv("delay.csv", index=False)
out = df.loc[df.groupby("seed").val.idxmin()].copy()
out["search_s"] = df.groupby("seed").search_s.sum().values
out.to_csv("delay_selected.csv", index=False)
print(out.to_string())
