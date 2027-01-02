"""Exploratory reservoir robustness check, x only, width 64 or 144."""

from holdout import *

width = int(sys.argv[1]) if len(sys.argv) > 1 else 144
prefix = "leak" if width == 144 else "leak64"
rows = []
for seed in range(10):
    (X, Y), (V, Z), (T, Q) = dataset(seed)
    mu, sd = X[:, :, 0].mean(), X[:, :, 0].std()
    X, V, T = [(a[:, :, :1] - mu) / sd for a in (X, V, T)]
    ym, ys = Y.mean(0), Y.std(0)
    Y = (Y - ym) / ys
    with t.inference_mode():
        for leak in (1.0, 0.5, 0.2):
            best = np.inf
            start = clock()
            for r in (0.3, 0.9, 1.2):
                for gain in (0.1, 0.5, 1.0):
                    t.manual_seed(seed)
                    m = Cell(1, 3, f"E_{width}_{r}_0.1")
                    m.U.mul_(gain)

                    def feature(x, m=m, alpha=leak):
                        h = x.new_zeros(len(x), width)
                        for u in x.unbind(1):
                            v = t.tanh(u @ m.U + h @ m.W + m.b)
                            h = v if alpha == 1 else (1 - alpha) * h + alpha * v
                        return h

                    H, HV = feature(X), feature(V)
                    for lam in (1e-6, 1e-3, 0.1):
                        W, b = ridge(H, Y, lam)
                        val = float((((HV @ W + b) * ys + ym - Z) ** 2).mean())
                        if val < best:
                            best, fn, w, c, setting = val, feature, W, b, (r, gain, lam)
            elapsed = clock() - start
            err = float((((fn(T) @ w + c) * ys + ym - Q) ** 2).mean())
            times = []
            for _ in range(22):
                start = clock()
                fn(T[:1]) @ w + c
                times.append(1000 * (clock() - start))
            rows.append(
                dict(
                    seed=seed,
                    leak=leak,
                    val=best,
                    test=err,
                    setting=setting,
                    search_s=elapsed,
                    ms=np.median(times[1:]),
                )
            )
    print(seed, flush=True)
df = pd.DataFrame(rows)
df.to_csv(prefix + ".csv", index=False)
out = df.loc[df.groupby("seed").val.idxmin()].copy()
out["search_s"] = df.groupby("seed").search_s.sum().values
out.to_csv(prefix + "_selected.csv", index=False)
print(df.groupby("leak").test.mean(), out.test.mean())
