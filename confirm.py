"""Fresh seeds 10..19, x only. Lock leak at 0.2, keep the same validation grid."""

from holdout import *

seed = int(sys.argv[1])
(X, Y), (V, Z), (T, Q) = dataset(seed)
mu, sd = X[:, :, 0].mean(), X[:, :, 0].std()
X, V, T = [(a[:, :, :1] - mu) / sd for a in (X, V, T)]
ym, ys = Y.mean(0), Y.std(0)
Y = (Y - ym) / ys


def mse(a, y):
    return float(((a * ys + ym - y) ** 2).mean())


rows = []


def record(name, fn, best, setting, elapsed, size, count):
    with t.inference_mode():
        error = mse(fn(T), Q)
        times = []
        for _ in range(22):
            start = clock()
            fn(T[:1])
            times.append(1000 * (clock() - start))
        rows.append(
            dict(
                seed=seed,
                model=name,
                test=error,
                val=best,
                setting=setting,
                search_s=elapsed,
                ms=np.median(times[1:]),
                bytes=size,
                trainable=count,
            )
        )
        print(seed, name, error, flush=True)


t.manual_seed(seed)
tic = clock()
m = Cell(1, 3, "D4")
opt = t.optim.Adam(m.parameters(), lr=0.003)
gen = t.Generator().manual_seed(seed)
best = np.inf
for epoch in range(1, 41):
    for i in t.randperm(800, generator=gen).split(160):
        opt.zero_grad()
        loss = (m(X[i]) - Y[i]).square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    if epoch % 5 == 0:
        with t.no_grad():
            v = mse(m(V), Z)
        if v < best:
            best, chosen, at = v, deepcopy(m), epoch
record(
    "D4",
    chosen,
    best,
    at,
    clock() - tic,
    sum(p.numel() * 4 for p in m.state_dict().values()),
    sum(p.numel() for p in m.parameters()),
)
with t.inference_mode():
    for width in (64, 144):
        for alpha in (1.0, 0.2):
            best = np.inf
            tic = clock()
            for r in (0.3, 0.9, 1.2):
                for gain in (0.1, 0.5, 1.0):
                    t.manual_seed(seed)
                    m = Cell(1, 3, f"E_{width}_{r}_0.1")
                    m.U.mul_(gain)

                    def feature(x, m=m):
                        h = x.new_zeros(len(x), width)
                        for u in x.unbind(1):
                            v = t.tanh(u @ m.U + h @ m.W + m.b)
                            h = v if alpha == 1 else (1 - alpha) * h + alpha * v
                        return h

                    H, HV = feature(X), feature(V)
                    for lam in (1e-6, 1e-3, 0.1):
                        W, b = ridge(H, Y, lam)
                        val = mse(HV @ W + b, Z)
                        if val < best:
                            best, fn, w, c, setting = val, feature, W, b, (r, gain, lam)
            record(
                f"E{width}_{alpha}",
                lambda x: fn(x) @ w + c,
                best,
                setting,
                clock() - tic,
                sum(p.numel() * 4 for p in m.state_dict().values()),
                3 * (width + 1),
            )
pd.DataFrame(rows).to_csv(f"confirm{seed}.csv", index=False)
