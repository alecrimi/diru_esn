# Does dendritic compartmentalization improve temporal prediction at a given cost?

Start with [the results guide](RESULTS.md) for the numerical comparisons, uncertainty and links to the underlying CSVs. The two main experiments are Lorenz forecasting and neonatal seizure detection.

## Verify the paper in two commands

From this directory with Python 3.12 in a virtual environment, run

```bash
python -m pip install -r requirements-report.txt
python reproduce.py
```

This rebuilds five LaTeX table fragments and five PDF figures using saved seed and infant records. It compares all five tables against [the manuscript copies](results/paper) and exits with an error on a mismatch. No training, Git checkout, EEG download or GPU is needed. The EEG check compares per-infant label counts against labels.csv. It cannot verify raw signal preprocessing without the EDFs.

Each command creates a new directory under `runs/` and prints its path. Open its `paper/` for the figures and table rows and `results/` for CSVs. The original measurements and manuscript remain untouched. Compare the output before copying it into a revision. The manuscript narrative and abstract are written separately.

## Train from scratch

Use Linux with Python 3.12 and CPU PyTorch. Install the full dependencies once, then choose one experiment or both.

```bash
python -m pip install -r requirements.txt
python reproduce.py lorenz
python reproduce.py eeg --data /path/to/helsinki
python reproduce.py all --data /path/to/helsinki
```

Lorenz trajectories are simulated locally. EEG training needs the [Helsinki data and corrected labels](eeg/README.md). The runner sets OpenBLAS to one thread and runs training jobs serially. Full retraining can take hours. The archived jobs used concurrent workers, so expect different timings. Report mode is the only mode that requires an exact match to the archived tables.

## Where to start reading the code

- [reproduce.py](reproduce.py) defines the study order, seed groups and output directories. Use it as the entry point. Individual scripts write into their working directory.
- [bench.py](bench.py) defines the Lorenz recurrent cell. [holdout.py](holdout.py) implements the test protocol. [confirm.py](confirm.py) fixes the leak comparison on new seeds.
- [eeg/prepare.py](eeg/prepare.py) builds the input windows. [eeg/run.py](eeg/run.py) implements the EEG-specific architectures and infant splits.
- [report.py](report.py) and [eeg/analyze.py](eeg/analyze.py) turn experimental records into paper exhibits.
- [vendor/DIRU](vendor/DIRU) contains the complete upstream source snapshot. [Provenance](vendor/README.md) explains how it is used. The upstream results directory is separate from this study.
- The historical pilot in deferred_eeg is excluded from all paper comparisons. Only its archive importer is useful for preparing Helsinki files.
