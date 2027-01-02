"""Reproduce the 40-feature Helsinki GitHub preprocessing at 588b000."""

import numpy as np, pandas as pd, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import butter, filtfilt, resample
import pyedflib


def extract(pair):
    root, k = pair
    path = root / "compatible" / f"eeg{k}.edf"
    if not path.exists():
        path = root / path.name
    with pyedflib.EdfReader(str(path)) as f:
        assert all(f.getSampleFrequency(i) == 256 for i in range(14))
        x = np.stack([f.readSignal(i) for i in range(14)])
        seconds = f.file_duration
    x = filtfilt(*butter(4, [0.5, 50], fs=256, btype="band"), x, axis=1)
    x = np.diff(x, axis=0)[[1, 2, 3, 4, 11, 12, 7, 8]]
    x = ((x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8))[:, :15417]
    starts = np.arange(0, 15417 - 768, 192)
    windows = np.stack([x[:, i : i + 768] for i in starts])
    bands = []
    for lo, hi in [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 50)]:
        b, a = butter(4, [lo / 128, hi / 128], btype="band")
        bands.append(
            resample(filtfilt(b, a, windows, axis=2), 11, axis=2).transpose(0, 2, 1)
        )
    return np.concatenate(bands, 2).astype("float32"), seconds


if __name__ == "__main__":
    root = Path(sys.argv[1])
    path = root / "annotations_2017_A_fixed.csv"
    ann = pd.read_csv(path)
    literal = pd.read_csv(path, header=None)
    starts = np.arange(0, 15417 - 768, 192)
    with ProcessPoolExecutor(3) as pool:
        X, seconds = zip(*pool.map(extract, [(root, k) for k in range(1, 80)]))
    assert np.array_equal(ann.count(), seconds)

    def labels(a):
        return np.array(
            [a[j : j + 768].sum(0) > 384 for j in starts], dtype="float32"
        ).T

    y = labels(ann.iloc[:61].to_numpy().repeat(256, 0))
    raw = labels(literal.to_numpy())
    X = np.stack(X)
    assert X.shape == (79, 77, 11, 40) and np.isfinite(X).all()
    np.savez("features.npz", X=X, aligned=y, literal=raw, starts=starts)
    print(X.shape, y.sum(), raw.sum(), (y != raw).sum())
    pd.DataFrame(
        dict(
            recording=range(1, 80),
            aligned=y.sum(1),
            literal=raw.sum(1),
            changed=(y != raw).sum(1),
        )
    ).to_csv("labels.csv", index=False)
