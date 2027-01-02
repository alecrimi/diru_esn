"""Additional LSTM baseline for the independent trajectory comparisons."""

import sys
import pandas as pd
from holdout import study

for seed in map(int, sys.argv[1:]):
    rows = []
    for d in (3, 1) if seed < 10 else (1,):
        rows.extend(study(seed, d, lstm_only=True))
    pd.DataFrame(rows).to_csv(f"lstm{seed}.csv", index=False)
