# Deferred EEG pilot

Excluded from the Lorenz paper. Run from this directory after setting PYTHONPATH to include the parent directory.

    export PYTHONPATH=..:$PYTHONPATH
    python eeg.py /path/to/expert_A_5sec_1chunk_64Hz.hdf5
    python sensitivity.py /path/to/expert_A_5sec_1chunk_64Hz.hdf5
    python verify_auc.py

pilotK.csv contains metrics for each of five folds, with held-out predictions in pilotK_scores.csv. pilot_sensitivity.csv records the post-hoc gain and pooling tests. The original pilot used final-state readout and unit input gain.


The pilot reads inputs/results_expert_A/expert_A_5sec_1chunk_64Hz.hdf5 from https://www.kaggle.com/datasets/lunagutierrez/neonatal-eeg . SHA256 is 8bdfc7947b8430c045eb32abcdce40e2628fd7ce67840d85cf4908a73e6ac995. Data are not redistributed. The matrix lacks usable subject metadata. Neither patient separation nor provenance back to specific Helsinki files could be verified. Treat only as a clip classification pilot. Do not compare it directly with patient-held-out results.

For the original Helsinki recording experiment obtain eeg1.edf through eeg79.edf and annotations_2017_A_fixed.csv (79 columns, one second per row, ID header) in one directory. See https://doi.org/10.5281/zenodo.2547147 . An annotation copy was located at https://github.com/inadk/eeg_neonatal_seizure_detection/tree/HEAD/data . Check the file against the original before use.

    python eeg.py /path/to/recordings literal
    python eeg.py /path/to/recordings aligned

Optional final argument is a zero-based fold number. Both modes use leave-one-recording-out, the first 15417 samples and the eight bipolar signals from helsinki_frequency_raw_bands_subset.py. Literal reproduces the script's header=None and sample indexing of one-second annotations. This is a diagnostic only. Aligned removes the header and repeats each second 256 times. Check class counts before interpreting short prefixes. Both use the shared detailed architecture and training procedure in bench.py, rather than the EEG script's attention cell and schedule. These recording-level modes have not been run on the original data. Pool held-out scores across infants for ROC and precision-recall analysis, retaining single-class folds. Do not tune a decision threshold on held-out labels.


## Original annotations and EDF transfer

audit_labels.py takes the path to annotations_2017_A_fixed.csv. The supplied file has SHA-256 5e4ad607041b5facd8aadfa5cc504e81d9d535239d1f563ce858846e7df2b6f0. It contains 79 numbered columns and 15,416 data rows padded with trailing blanks. annotation_audit.csv reports positive seconds per recording, including a separate count for the first 60 seconds. Signal alignment has not been verified.

To prepare one EDF for upload run python prepare_edf.py eeg1.edf. Each ZIP contains one lossless chunk and the original file digest. Upload all numbered parts. To reconstruct the EDF under a folder containing those parts run python prepare_edf.py --join folder. The script searches subdirectories, checks the digest and refuses to replace conflicting files. Input EDFs are preserved. Run the split command once per file in a directory with room for an additional copy.

## Zenodo v4 and single archive

Stevenson et al., https://doi.org/10.5281/zenodo.4940267 (CC BY 4.0). The v4 MD5 for the uploaded CSV matched c70e06649d7ddff33913c14dd1691670. eeg1.edf matched db6659835476f60bcf9a6b20f63c641d. The first recording has 6,993 seconds, matching its annotation count. Its 21 channels have 1,790,208 samples each at 256 Hz. Duration agreement alone cannot verify event alignment. No other EDF was verified.

Run python bundle_eeg.py /path/to/edf_folder to create helsinki_edfs.zip with all 79 originals and their MD5 digests. Share a single accessible download link. The optional --prefix mode requires numpy scipy pyedflib and produces helsinki_prefix.zip for direct chat upload. It contains only the 77 subband windows from each short prefix plus IDs, start samples and durations. Load with numpy.load, allow_pickle=False. Labels must be derived separately from the corrected per-second CSV. Both modes were tested on the first recording only.

## Updated archive audit

The supplied Drive ZIP supersedes the earlier one-recording access limitation. All 79 files were extracted, and recording_audit.csv records their durations and electrode orders. Run python check_archive.py archive.zip directory with the fixed annotation CSV already in directory. Files 4, 29 and 50 declare EDF+C without an annotations channel. Separate copies in compatible/ have the reserved format field cleared. Signal bytes were verified unchanged. The existing replication modes preserve positional indexing, which varies anatomically across the three orders. Harmonize by electrode name before a new anatomical comparison. Duration agreement does not independently verify individual seizure onsets.
