"""Three independent trajectories per seed. Only validation is used for model selection."""

from bench import *
from itertools import combinations_with_replacement
from copy import deepcopy


def dataset(seed):
    np.random.seed(seed)

    def draw(n):
        state = np.random.rand(3)
        traj = []
        for _ in range(5000):
            x, y, z = state
            state = np.array(
                [
                    x + 10.0 * (y - x) * 0.01,
                    y + (x * (28.0 - z) - y) * 0.01,
                    z + (x * y - 8 / 3 * z) * 0.01,
                ]
            )
            traj.append(state)
        idx = np.random.randint(0, 4945, n)
        a = t.tensor(np.array(traj), dtype=t.float32)
        return a[idx[:, None] + np.arange(50)], a[idx + 54]

    return draw(800), draw(200), draw(200)


def ridge(H, Y, lam):
    H, Y = H.double(), Y.double()
    A = H - H.mean(0)
    W = t.linalg.solve(A.T @ A + lam * t.eye(A.size(1)), A.T @ (Y - Y.mean(0)))
    return W.float(), (Y.mean(0) - H.mean(0) @ W).float()


def polynomial(X):
    a = X[:, -1]
    return t.stack(
        [
            a[:, list(c)].prod(1)
            for k in (1, 2, 3)
            for c in combinations_with_replacement(range(a.size(1)), k)
        ],
        1,
    )


class LSTM64(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.core = nn.LSTM(d, 64, batch_first=True)
        self.head = nn.Linear(64, 3)

    def forward(self, x):
        states, _ = self.core(x)
        return self.head(states[:, -1])


def study(seed, d, lstm_only=False):
    (X, Y), (V, Z), (T, Q) = dataset(seed)
    mu, sd = X.mean((0, 1))[:d], X.std((0, 1))[:d]
    ym, ys = Y.mean(0), Y.std(0)

    def norm(a):
        return (a[:, :, :d] - mu) / sd

    X, V, T = map(norm, (X, V, T))
    Y = (Y - ym) / ys
    shuffle = t.randperm(49, generator=t.Generator().manual_seed(seed + 500))
    shuffled = T[:, t.cat([shuffle, t.tensor([49])])]
    results = []

    def mse(pred, true):
        return ((pred * ys + ym - true) ** 2).mean().item()

    def evaluate(name, fn, params, size, fit, selection, val, setting):
        with t.inference_mode():
            pred = fn(T)
            error = mse(pred, Q)
            altered = mse(fn(shuffled), Q)
            last = mse(fn(T[:, -1:]), Q)
            fn(T[:1])
            times = []
            for _ in range(21):
                tic = clock()
                fn(T[:1])
                times.append(1000 * (clock() - tic))
            results.append(
                dict(
                    seed=seed,
                    d=d,
                    model=name,
                    test=error,
                    shuffled=altered,
                    last=last,
                    val=val,
                    trainable=params,
                    bytes=size,
                    fit_s=fit,
                    search_s=selection,
                    ms=np.median(times),
                    setting=setting,
                )
            )
            print(seed, d, name, error, flush=True)

    for name in ["LSTM64"] if lstm_only else ["D4", "block4"]:
        t.manual_seed(seed)
        start = clock()
        m = LSTM64(d) if lstm_only else Cell(d, 3, name)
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
        elapsed = clock() - start
        evaluate(
            name,
            chosen,
            sum(p.numel() for p in m.parameters()) - (3072 if name == "block4" else 0),
            sum(p.numel() * 4 for p in m.state_dict().values()),
            elapsed,
            elapsed,
            best,
            f"epoch={at}",
        )
    if lstm_only:
        return results
    with t.inference_mode():
        for name in ["linear", "cubic", "ESN64", "ESN144"]:
            start = clock()
            best = np.inf
            grid = (
                [(0, 0)]
                if not name.startswith("E")
                else [(r, a) for r in (0.3, 0.9, 1.2) for a in (0.1, 0.5, 1.0)]
            )
            for r, a in grid:
                tic = clock()
                size = 0
                if r:
                    n = int(name[3:])
                    t.manual_seed(seed)
                    m = Cell(d, 3, f"E_{n}_{r}_0.1")
                    m.U.mul_(a)
                    size = sum(p.numel() * 4 for p in m.buffers())
                    feat = m.features
                else:
                    feat = polynomial if name == "cubic" else lambda x: x[:, -1]
                H = feat(X)
                cost = clock() - tic
                HV = feat(V)
                for lam in (1e-6, 1e-3, 0.1):
                    tic = clock()
                    W, b = ridge(H, Y, lam)
                    fit = cost + clock() - tic
                    v = mse(HV @ W + b, Z)
                    if v < best:
                        best = v
                        num = W.numel() + 3
                        chosen = (
                            lambda x, f=feat, w=W, bias=b: f(x) @ w + bias,
                            num,
                            size + 4 * num,
                            fit,
                            f"r={r} gain={a} ridge={lam}",
                        )
            fn, num, storage, fit, setting = chosen
            evaluate(name, fn, num, storage, fit, clock() - start, best, setting)
    return results


if __name__ == "__main__":
    seed = int(sys.argv[1])
    rows = []
    for d in (3, 1):
        rows += study(seed, d)
        pd.DataFrame(rows).to_csv(f"test{seed}.csv", index=False)
