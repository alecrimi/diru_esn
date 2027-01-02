"""Raw Lorenz validation sweep. Independent trajectory tests live in holdout.py."""

import os, sys, time
import torch as t, numpy as np, pandas as pd
from torch import nn
from sklearn.metrics import roc_auc_score, average_precision_score

t.set_num_threads(1)
clock = time.perf_counter


def lorenz(seed):
    np.random.seed(seed)

    def sample(n):
        x, y, z = np.random.rand(3)
        a = []
        for _ in range(5000):
            x, y, z = (
                x + 0.1 * (y - x),
                y + 0.01 * (x * (28 - z) - y),
                z + 0.01 * (x * y - 8 * z / 3),
            )
            a.append([x, y, z])
        i = np.random.randint(4945, size=n)
        a = t.tensor(a, dtype=t.float)
        return a[i[:, None] + np.arange(50)], a[i + 54]

    return *sample(800), *sample(200)


class Cell(nn.Module):
    """E_N_radius_density denotes a fixed reservoir. D4 fuses four dense branches.

    blockK restricts recurrent connections to K diagonal blocks. The mask
    changes connectivity but still uses dense matrix storage and arithmetic.
    """

    def __init__(self, d, o, name):
        super().__init__()
        self.name = name
        if name.startswith("E"):
            _, n, r, p = name.split("_")
            n = int(n)
            W = t.randn(n, n) * (t.rand(n, n) < float(p))
            self.register_buffer("W", W * (float(r) / t.linalg.eigvals(W).abs().max()))
            self.register_buffer("U", t.rand(d, n) * 2 - 1)
            self.register_buffer("b", t.rand(n) * 2 - 1)
        else:
            n = 64
            self.x = nn.Linear(d, n)
            self.h = nn.Linear(n, n)
            self.g = nn.Linear(n + d, n)
            self.s = nn.Linear(n, n)
            self.m = nn.Linear(n + d, n)
            self.p = nn.Linear(n, n)
            if name in ["noGate", "neither"]:
                self.g = None
            if name in ["noMod", "neither"]:
                self.m = None
            if name.startswith("block"):
                idx = t.arange(n) // (n // int(name[5:]))
                self.register_buffer("mask", (idx[:, None] == idx).float())
        self.out = nn.Linear(n, o)

    def features(self, X):
        h = X.new_zeros(len(X), self.out.in_features)
        if hasattr(self, "W"):
            for x in X.unbind(1):
                h = t.tanh(x @ self.U + h @ self.W + self.b)
            return h
        w = self.h.weight
        if hasattr(self, "mask"):
            w = w * self.mask
        for x in X.unbind(1):
            # Local activation and gate, followed by somatic integration and global modulation.
            u = t.cat((x, h), 1)
            a = t.tanh(self.x(x) + nn.functional.linear(h, w, self.h.bias))
            if self.g is not None:
                a = a * self.g(u).sigmoid()
            a = self.s(a).tanh()
            if self.m is not None:
                a = a * self.m(u).sigmoid()
            h = (h + self.p(a)).tanh()
        return h

    def forward(self, X):
        return self.out(self.features(X))


names = ["D4", "noGate", "noMod", "neither", "block2", "block4", "block8"] + [
    f"E_{n}_{r}_{p}"
    for n in (32, 64, 128, 160)
    for r in (0.3, 0.9, 1.2)
    for p in (0.1, 0.5, 1.0)
]


def run(data, name, seed, epochs=80, eeg=False):
    X, Y, V, Z = data
    t.manual_seed(seed)
    start = clock()
    model = Cell(X.size(2), Y.size(1), name)
    if name.startswith("E"):
        with t.no_grad():
            H = t.cat([model.features(x) for x in X.split(512)]).double()
            A = H - H.mean(0)
            W = t.linalg.solve(
                A.T @ A + 1e-3 * t.eye(A.size(1)),
                A.T @ (Y.double() - Y.double().mean(0)),
            )
            model.out.weight.copy_(W.T)
            model.out.bias.copy_(Y.mean(0) - H.mean(0) @ W)
    else:
        opt = t.optim.Adam(model.parameters(), lr=0.001)
        loss = nn.BCEWithLogitsLoss() if eeg else nn.MSELoss()
        gen = t.Generator().manual_seed(seed)
        for epoch in range(epochs):
            for i in t.randperm(len(X), generator=gen).split(64 if eeg else 32):
                opt.zero_grad()
                err = loss(model(X[i]), Y[i])
                err.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
    fit = clock() - start
    with t.inference_mode():
        pred = model(V)
        model(V[:1])
        lat = []
        for _ in range(21):
            start = clock()
            model(V[:1])
            lat.append((clock() - start) * 1000)
        row = dict(
            seed=seed,
            model=name,
            trainable=sum(p.numel() for p in model.parameters()),
            bytes=sum(
                p.numel() * p.element_size() for p in model.state_dict().values()
            ),
            seconds=fit,
            ms=np.median(lat),
        )
        if eeg:
            score = pred.sigmoid() if not name.startswith("E") else pred
            return row, score.flatten().numpy()
        row.update(
            mse=float(((Z - pred) ** 2).mean()),
            persistence=float(((Z - V[:, -1]) ** 2).mean()),
        )
        return row


if __name__ == "__main__":
    seed = int(sys.argv[1])
    data = lorenz(seed)
    for i, name in enumerate(names):
        row = run(data, name, seed)
        pd.DataFrame([row]).to_csv(
            f"L{seed}.csv", mode="a" if i else "w", header=not i, index=False
        )
        print(row, flush=True)
