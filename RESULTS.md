# Reading the results behind the paper

## What does the leak comparison establish?

On seeds 10–19 the models saw 50 values of x and predicted all three Lorenz coordinates five steps ahead. The test trajectory was independent of training and validation. A smaller update fraction retains more of the previous reservoir state. It reversed the comparison with DIRU in this experiment.

| Model | Mean test MSE ↓ | Trainable | Model KiB | Fit and selection s | Inference ms |
|---|---:|---:|---:|---:|---:|
| Full DIRU | 0.2231 | 21,251 | 83.0 | 30.20 | 5.12 |
| LSTM 64 | 0.2376 | 17,347 | 67.8 | 10.05 | 0.27 |
| ESN 144 | 0.7728 | 435 | 83.8 | 1.76 | 0.99 |
| Leaky ESN 144 | 0.0169 | 435 | 83.8 | 1.67 | 2.00 |

[All six configurations](results/lorenz/confirmation_summary.csv) · [Paired uncertainty](results/lorenz/paired.csv) · [Paper rows](results/paper/confirmation.tex)

Read E144_0.2 as 144 units and update fraction 0.2. E144_1.0 uses the standard update. The leaky model had lower error than DIRU on all ten seeds. The mean paired MSE difference was −0.2063 with a 95% seed-bootstrap interval of [−0.2601, −0.1564]. The LSTM difference interval included zero. LSTM had the lowest median inference latency among these models.

To trace the 0.0169 entry, follow E144_0.2 from [seed 10](results/lorenz/confirm10.csv) through confirm19.csv. The final section of report.py groups those records by model, adds the matching LSTM runs, and writes confirmation.tex and confirm.pdf. Fit and latency are medians. Parameter storage includes fixed weights and masks, excluding optimizer state, activations and data. [Process memory](results/lorenz/memory.csv) is a separate Linux peak RSS probe. Only Lorenz rows are relevant.

## Why are there different Lorenz MSEs?

| Question | Code and saved evidence | Paper output |
|---|---|---|
| What does upstream training produce? | reference.py → [minimum and final validation losses](results/lorenz/reference_summary.csv) | Reference discussion |
| What changes when gates or connectivity change? | bench.py and control.py → L0–L9 and [raw validation summary](results/lorenz/mse_summary.csv) | mse.tex, cost.pdf, grid.pdf |
| Does splitting dense maps change the function? | equivalence.py → [output and gradient errors](results/lorenz/equivalence.csv) | Equivalence discussion |
| Does input scale affect saturation? | saturation.py → [saturation measurements](results/lorenz/lorenz_saturation.csv) | Scale control |
| Does history help on unseen trajectories? | holdout.py and lstm.py → [test summary](results/lorenz/holdout_summary.csv) | held.tex, holdout.pdf |
| What motivated the follow-up? | delay.py and leak.py → [delay selection](results/lorenz/delay_selected.csv), [64 units](results/lorenz/leak64_selected.csv), [144 units](results/lorenz/leak_selected.csv) | Exploratory controls |
| Does the leak advantage persist on fresh seeds? | confirm.py and lstm.py → [confirmation](results/lorenz/confirmation_summary.csv) | confirmation.tex, confirm.pdf |

Seeds 0–9 were used for exploration. In the independent test with x alone, DIRU averaged 0.211 and standard ESN 144 averaged 0.419. With all coordinates visible, ESN 144 reached 0.0000307. Keep observation conditions and seed groups separate. In paired.csv, raw means validation, 1 and 3 indicate the number of observed coordinates, and confirmation identifies fresh seeds.

D4 combines four dense compartments at width 64. Repartitioning the same dense maps preserves the computation. block4 restricts recurrent connections and raised raw validation MSE from 0.103 to 0.133. The effective count subtracts masked weights, but the implementation still allocates dense tensors. noGate removes local gating, noMod removes global modulation and neither removes both.

## Does the same ranking hold for EEG?

| Model | Pooled AUROC ↑ | Average precision ↑ | Trainable | Model KiB |
|---|---:|---:|---:|---:|
| EEG DIRU | 0.575 | 0.176 | 10,021 | 39.1 |
| LSTM | 0.524 | 0.141 | 9,505 | 37.1 |
| ESN | 0.644 | 0.247 | 81 | 38.1 |
| Leaky ESN | 0.611 | 0.290 | 81 | 38.1 |

[Protocol](eeg/README.md) · [Window predictions](eeg/predictions.csv) · [Metrics and intervals](eeg/summary.csv) · [Fold costs](eeg/costs.csv)

The standard ESN led on AUROC and the leaky ESN led on average precision. Only ten infants contributed positive windows in the first minute. All paired AUROC intervals against DIRU included zero. The data do not establish a clear winner.

Each of 79 held-out infants contributes 77 windows. eeg/analyze.py pools the 6,083 scores in eeg/aligned/scores*.csv, checks cost*.csv, and resamples whole infants for uncertainty. The outputs are eeg_performance.tex, eeg_cost.tex and eeg_curves.pdf. The auc column pools all windows. macro_auc averages only the five infants with both classes. Earlier pilot scores are excluded.
