"""Fresh Linux process per measurement, one training epoch or a full ridge solve."""

from bench import *
from resource import getrusage, RUSAGE_SELF
import subprocess


def rss():
    return getrusage(RUSAGE_SELF).ru_maxrss / 1024


if len(sys.argv) == 4:
    path, task, name = sys.argv[1:]
    if task == "EEG":
        from deferred_eeg.eeg import pilot
        from pathlib import Path

        X, y, split = pilot(Path(path))
        i, j = next(split)
        mu = X[i].mean((0, 1))
        sd = X[i].std((0, 1)) + 1e-8
        data = [
            t.tensor(a, dtype=t.float)
            for a in ((X[i] - mu) / sd, y[i, None], (X[j] - mu) / sd, y[j, None])
        ]
        del X, y, split
    else:
        data = lorenz(0)
    base = rss()
    run(data, name, 0, 1, task == "EEG")
    print(task, name, base, rss(), sep=",")
else:
    with open("memory.csv", "w") as f:
        print("task,model,pre_fit_peak_MiB,process_peak_MiB", file=f, flush=True)
        for task in ["Lorenz", "EEG"] if len(sys.argv) > 1 else ["Lorenz"]:
            for name in ["D4", "block4", "neither", "E_64_0.9_0.1", "E_160_0.9_0.1"]:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        sys.argv[1] if len(sys.argv) > 1 else "-",
                        task,
                        name,
                    ],
                    check=True,
                    stdout=f,
                )
