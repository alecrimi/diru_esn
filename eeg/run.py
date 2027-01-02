"""One held-out infant per fold. Run from this directory after prepare.py."""

import time, sys, resource
from pathlib import Path
import numpy as np, pandas as pd, torch as t
from torch import nn
from copy import deepcopy

t.set_num_threads(1)
clock = time.perf_counter


class DIRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.x = nn.Linear(40, 128)
        self.r = nn.Linear(32, 128)
        self.g = nn.Linear(128, 4)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(32, 1)

    def forward(self, x):
        h = x.new_zeros(len(x), 32)
        for u in self.x(x).unbind(1):
            a = t.tanh(u + self.r(h))
            h = (a.view(-1, 4, 32) * self.g(a).softmax(1).unsqueeze(2)).sum(1)
        return self.out(self.drop(h)).flatten()


class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(40, 32, batch_first=True)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(32, 1)

    def forward(self, x):
        return self.out(self.drop(self.lstm(x)[0][:, -1])).flatten()


class Reservoir(nn.Module):
    def __init__(self, alpha, n=80):
        super().__init__()
        self.alpha = alpha
        W = t.randn(n, n) * (t.rand(n, n) < 0.1)
        self.register_buffer("W", W * (0.9 / t.linalg.eigvals(W).abs().max()))
        self.register_buffer("U", 0.1 * (2 * t.rand(40, n) - 1))
        self.register_buffer("b", 2 * t.rand(n) - 1)
        self.out = nn.Linear(n, 1)

    def features(self, x):
        h = x.new_zeros(len(x), len(self.W))
        for u in x.unbind(1):
            z = t.tanh(u @ self.U + h @ self.W + self.b)
            h = z if self.alpha == 1 else (1 - self.alpha) * h + self.alpha * z
        return h

    def forward(self, x):
        return self.out(self.features(x)).flatten()

    @t.no_grad()
    def fit(self, X, y, pw):
        H = t.cat([self.features(a) for a in X.split(512)]).double()
        A = t.cat((H, t.ones_like(H[:, :1])), 1)
        w = t.where(y == 1, pw, 1.0).double()
        penalty = t.eye(A.size(1), dtype=t.double) * 0.001
        penalty[-1, -1] = 0
        coef = t.linalg.solve(A.T @ (w[:, None] * A) + penalty, A.T @ (w * y))
        self.out.weight.copy_(coef[:-1].view(1, -1))
        self.out.bias.copy_(coef[-1:])


def train(model, X, y, V, z, pw, seed):
    opt = t.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    warm = t.optim.lr_scheduler.LinearLR(
        opt, start_factor=0.1, end_factor=1.0, total_iters=3
    )
    plat = t.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.5, patience=4, min_lr=1e-5
    )
    gen = t.Generator().manual_seed(seed)
    best = np.inf
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    for epoch in range(1, 41):
        model.train()
        for i in t.randperm(len(y), generator=gen).split(32):
            opt.zero_grad()
            loss = criterion(model(X[i]), y[i])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with t.no_grad():
            val = nn.functional.binary_cross_entropy_with_logits(model(V), z).item()
        if epoch <= 3:
            warm.step()
        else:
            plat.step(val)
        if val < best:
            best, at, state = val, epoch, deepcopy(model.state_dict())
        elif epoch - at >= 8:
            break
    model.load_state_dict(state)
    return epoch, at


def fold(k, A, Y, mode):
    seed = 2027 + k
    other = np.delete(np.arange(79), k)
    val = np.random.default_rng(seed).choice(other, 8, replace=False)
    fit = np.setdiff1d(other, val)
    assert len(fit) == 70 and k not in val and k not in fit
    X = A[fit].flatten(0, 1)
    mu = X.mean((0, 1))
    sd = X.std((0, 1), correction=0) + 1e-8
    X = (X - mu) / sd
    y = Y[fit].flatten()
    V, z = (A[val].flatten(0, 1) - mu) / sd, Y[val].flatten()
    T = (A[k] - mu) / sd
    assert 0 < y.sum() < len(y)
    pw = (len(y) - y.sum()) / y.sum()
    scores = pd.DataFrame(
        dict(
            infant=k + 1,
            start_sample=np.arange(77) * 192,
            label=Y[k].numpy().astype(int),
        )
    )
    metrics = []
    for name, make in [
        ("ESN", lambda: Reservoir(1.0)),
        ("Leaky", lambda: Reservoir(0.2)),
        ("DIRU", DIRU),
        ("LSTM", LSTM),
    ]:
        t.manual_seed(seed)
        start = clock()
        model = make()
        reservoir = isinstance(model, Reservoir)
        if reservoir:
            model.fit(X, y, pw)
            epoch = at = 0
        else:
            epoch, at = train(model, X, y, V, z, pw, seed)
        seconds = clock() - start
        model.eval()
        with t.inference_mode():

            def predict(x):
                s = model(x)
                return s if reservoir else s.sigmoid()

            scores[name] = predict(T).numpy()
            latency = []
            for _ in range(22):
                tic = clock()
                predict(T[:1])
                latency.append(1000 * (clock() - tic))
        metrics.append(
            dict(
                infant=k + 1,
                model=name,
                trainable=sum(v.numel() for v in model.parameters()),
                bytes=sum(v.numel() * 4 for v in model.state_dict().values()),
                seconds=seconds,
                ms=np.median(latency[1:]),
                epochs=epoch,
                selected=at,
                fit_positive=int(y.sum()),
                validation_positive=int(z.sum()),
                validation_ids=" ".join(map(str, val + 1)),
            )
        )
        print(mode, k + 1, name, round(seconds, 2), epoch, flush=True)
    scores.to_csv(f"{mode}/scores{k + 1}.csv", index=False)
    pd.DataFrame(metrics).to_csv(f"{mode}/cost{k + 1}.csv", index=False)


if __name__ == "__main__":
    mode = sys.argv[1]
    Path(mode).mkdir(exist_ok=True)
    data = np.load("features.npz")
    A = t.from_numpy(data["X"])
    Y = t.from_numpy(data[mode])
    for k in range(int(sys.argv[2]), 79, int(sys.argv[3])):
        if not Path(f"{mode}/cost{k + 1}.csv").exists():
            fold(k, A, Y, mode)
