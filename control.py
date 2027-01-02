"""Sensitivity to input scale and to freezing the recurrent feature extractor."""

from bench import *


def control(data, name, seed, eeg=False):
    X, Y, V, Z = data
    t.manual_seed(seed)
    start = clock()
    model = Cell(X.size(-1), Y.size(1), name if name.startswith("E") else "D4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.out.requires_grad_(True)
    with t.inference_mode():
        if name.startswith("E"):
            mu = X.mean((0, 1))
            sd = X.std((0, 1))
            # Absorb train-only normalization into the input weights and bias.
            model.U.div_(sd[:, None])
            model.b.sub_(mu @ model.U)
        H = model.features(X).double()
        A = H - H.mean(0)
        W = t.linalg.solve(
            A.T @ A + 1e-3 * t.eye(A.size(1)), A.T @ (Y.double() - Y.double().mean(0))
        )
        model.out.weight.copy_(W.T)
        model.out.bias.copy_(Y.mean(0) - H.mean(0) @ W)
        fit = clock() - start
        pred = model(V)
        model(V[:1])
        lat = []
        for _ in range(21):
            start = clock()
            model(V[:1])
            lat.append((clock() - start) * 1000)
        return dict(
            seed=seed,
            model="Z" + name if name.startswith("E") else name,
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            bytes=sum(
                p.numel() * p.element_size() for p in model.state_dict().values()
            ),
            seconds=fit,
            ms=np.median(lat),
            mse=float(((Z - pred) ** 2).mean()),
        )


if __name__ == "__main__":
    rows = []
    for seed in range(10):
        data = lorenz(seed)
        for name in ["Frozen", "E_64_0.9_0.1", "E_144_0.9_0.1", "E_160_0.9_0.1"]:
            rows.append(control(data, name, seed))
    pd.DataFrame(rows).to_csv("controls.csv", index=False)
