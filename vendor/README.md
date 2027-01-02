# DIRU source snapshot

[alecrimi/DIRU at 588b0004c343db6c3c17a20ec0792f94c2f220d2](https://github.com/alecrimi/DIRU/tree/588b0004c343db6c3c17a20ec0792f94c2f220d2) is included in full, without Git metadata. See the [original README](DIRU/README.md) for attribution, citation and the upstream MIT declaration.

reference.py imports diru_multiseed_chaos.py directly from this folder. The EEG check reads helsinki_frequency_raw_bands_subset.py, omitting the unused tqdm import and Colab checkpoint directory creation in memory. The study implementation and saved results live outside this folder.

Verify the source files from code_results with `sha256sum -c vendor/SHA256SUMS`.
