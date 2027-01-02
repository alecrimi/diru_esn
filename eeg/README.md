# Neonatal EEG reproduction

Run commands from the parent code_results directory. To regenerate tables from the saved 79 folds, run `python reproduce.py report`. No patient waveforms or feature cache are distributed in the ZIP.

For retraining use [Stevenson et al., Zenodo v4](https://doi.org/10.5281/zenodo.4940267) (CC BY 4.0). Put annotations_2017_A_fixed.csv in the data directory. With the shared ZIP layout, import eeg1.edf through eeg79.edf and create compatible copies of recordings 4, 29 and 50 as follows. Skip the importer if the directory is already prepared.

```bash
python deferred_eeg/check_archive.py /path/to/zenodo_4940267.zip /path/to/helsinki
python reproduce.py eeg --data /path/to/helsinki
```

The importer writes recording_audit.csv. The runner extracts features, checks four recordings and dropout-disabled model logits against the bundled DIRU code, then trains and analyzes all folds. The full run checks window labels against features.npz. See [the archived reference check](reference_check.csv).

## Protocol

* Each recording provides 77 windows. The signal steps preserve the source's positional bipolar choices, whole-record normalization, 15,417-sample truncation and 11 resampled amplitudes per band. Three channel orders make anatomical interpretation uncertain. Signals are filtered offline. Do not treat latency as end-to-end online performance.
* labels.csv compares the aligned annotation count with a literal simulation of header=None and sample-based CSV offsets. Only aligned labels were used to fit and score the reported models. One-second annotations are expanded at 256 Hz, with a strict majority required. No seizure labels from outside the window are used.
* Outer fold k holds out infant k, k=1..79. The seed 2026+k controls a uniform sample of eight validation infants, initialization and epoch order. The remaining 70 infants determine feature normalization, class weights and model fitting. No held-out infant contributes to checkpoint or threshold selection. Validation can contain only negatives. Neural networks use the repository training schedule with unweighted validation BCE, positive-weighted training BCE, AdamW, three warmup epochs, a plateau factor of 0.5 with patience 4 and minimum learning rate 1e-5, and stopping patience 8. The four DIRU input projections are stacked as one matrix. The two ESNs use the same frozen random weights and ridge penalty. Their unbounded scores are used directly for ranking.
* predictions.csv contains one out-of-fold score per model, infant and window start sample. costs.csv lists fold composition, timings and model sizes. Wall time starts with construction and includes neural validation and checkpoint selection or reservoir construction, feature computation and ridge fitting. Inference uses median milliseconds over 21 single-window calls after warmup. Storage counts persistent float32 tensors including fixed weights. Values exclude preprocessing, training activations, optimizer and framework overhead. Four single-threaded workers ran concurrently on the shared CPU.
* summary.csv reports pooled metrics, threshold >0.5, 95% infant-bootstrap intervals (10,000 draws, seed 2027, discarding one-class draws), paired AUROC differences relative to DIRU via delta_lo/delta_hi, and the unweighted mean of the five mixed-infant AUROCs in mixed_infants.csv. Resampling reuses scores without refitting. AP denotes average precision. Comparisons among overlapping windows or folds are not independent. Pooled scores from different fitted models may differ in calibration. The short prefix cannot establish performance over complete recordings.
