"""Supply the pinned DIRU source checkout. Execute trusted upstream definitions only."""

from pathlib import Path
import numpy as np, sys, torch as t, pandas as pd
from run import DIRU, LSTM

src = Path(sys.argv[1]) / "helsinki_frequency_raw_bands_subset.py"
root = Path(sys.argv[2])
ns = {"__name__": "reference"}
text = (
    src.read_text()
    .replace("from tqdm import tqdm", "")
    .replace("Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)", "")
)
exec(compile(text, str(src), "exec"), ns)
data = np.load("features.npz")
results = []
for k in (1, 4, 8, 18):
    p = root / f"eeg{k}.edf"
    if (root / "compatible" / p.name).exists():
        p = root / "compatible" / p.name
    signal = ns["load_recording"](p)
    A = np.stack(
        [
            ns["compute_band_power_sequence"](signal[:, j : j + 768])
            for j in data["starts"]
        ]
    )
    X = data["X"][k - 1]
    delta = np.abs(X - A).max()
    assert np.allclose(A, X, atol=1e-6)
    results.append(dict(check="eeg" + str(k), max_error=delta))
t.manual_seed(42)
x = t.randn(8, 11, 40, dtype=t.float)
for kind, ours, ref in [
    ("DIRU", DIRU(), ns["DIRU"](40, 32, 1)),
    ("LSTM", LSTM(), ns["LSTMModel"](40, 32, 1)),
]:
    if kind == "DIRU":
        for a, b in [(ours.r, ref.cell.W_rec), (ours.g, ref.cell.gate)]:
            a.load_state_dict(b.state_dict())
        for key in ["weight", "bias"]:
            getattr(ours.x, key).data.copy_(
                t.cat([getattr(layer, key) for layer in ref.cell.W_in])
            )
    else:
        ours.lstm.load_state_dict(ref.lstm.state_dict())
    ours.out.load_state_dict(ref.fc.state_dict())
    a = ours.eval()(x)
    b = ref.eval()(x).flatten()
    delta = float((a - b).abs().max().detach())
    assert delta < 1e-6
    results.append(dict(check=kind, max_error=delta))
print(results)
pd.DataFrame(results).to_csv("reference_check.csv", index=False)
