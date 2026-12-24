# Repository preparation

- Created a standalone copy of Prj3 under `handwritten-digit-sequence-recognition`. The reorganization is applied to the original local folder after saving a backup of its code and result files.
- Renamed experiment notebooks, model modules, output directories, CSV files, checkpoint prefixes and result labels according to their architectures.
- Retained original contributor references in `ATTRIBUTION.md`.
- Cleared notebook outputs and execution counts. Historical numeric results remain in CSV files.
- Extracted the existing BiGRU and BiLSTM notebook graphs into model factory functions. Their original model modules contained only imports.
- Corrected the LSTM notebook comment to describe AdditiveAttention.
- Corrected the current architecture-comparison notebook VERSION to `CNN_bidirectional_GRU`, matching the existing graph. Historical CSV Version values are retained. Its last two rows say `CNN_bidirectional_LSTM` in Model and `CNN_bidirectional_GRU` in Version. The exact configuration for each past run cannot be reconstructed from those rows alone.
- Retained training settings, numerical metric definitions, decoding logic and recorded CSV measurements.
- Retained the original dependency snapshot. Full environment installation and retraining were not performed.

All reported accuracy values are historical numeric-match measurements. Repository preparation does not produce a new benchmark.

## GPU experiment update

See `GPU_RUN.md` for the native Windows TensorFlow 2.10 environment. The four notebooks now require a visible TensorFlow GPU, use memory growth and optional mixed precision, save per-run checkpoints and metadata, and preserve CSV string labels. Batched decoding retains the final generated token. Exact sequence accuracy, numeric-match accuracy, CER and END-token rate are reported separately. Existing result CSV files are unchanged. The current 20-epoch settings and per-notebook batch sizes were retained from the local working copies.

## Completed GPU results publication

- Retained completed output in all four experiment notebooks.
- Added a verified GPU results summary and updated the README to separate exact string metrics from historical numeric-match results.
- Audited saved predictions against test labels and recomputed metrics without retraining.
- Shortened local absolute project paths in displayed log messages for portability. Numeric output and training history are unchanged.
- Kept environments, dataset arrays and checkpoint binaries local according to the existing Git ignore rules.
- Documented the remaining host-RAM requirement of the current NumPy split implementation.
