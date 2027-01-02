"""Reproduce the upstream Lorenz training order, including RNG draws for both unused baselines."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor" / "DIRU"))
import diru_multiseed_chaos as ref
import pandas as pd
import time, sys

ref.torch.set_num_threads(1)
for seed in map(int, sys.argv[1:]):
    ref.torch.manual_seed(seed)
    ref.np.random.seed(seed)
    train = ref.DataLoader(ref.LorenzDataset(800, 50, 5), batch_size=32, shuffle=True)
    val = ref.DataLoader(ref.LorenzDataset(200, 50, 5), batch_size=32, shuffle=False)
    m = ref.DIRU(3, 64, 3, 4)
    ref.TractableDendriticRNN(3, 64, 3, 4)
    ref.LSTMModel(3, 64, 3)
    start = time.perf_counter()
    h = ref.train_model(m, train, val, num_epochs=80)
    elapsed = time.perf_counter() - start
    pd.DataFrame(h).assign(
        epoch=range(1, 81), seed=seed, fit_with_validation_s=elapsed
    ).to_csv(f"reference{seed}.csv", index=False)
    print(seed, min(h["val_loss"]), h["val_loss"][-1], elapsed, flush=True)
