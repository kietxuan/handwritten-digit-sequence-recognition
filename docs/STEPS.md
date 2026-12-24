# Experiment workflow

1. From the repository root, run `python utils/kaggle_download.py`.
2. Confirm `datasets/labels.csv` and `datasets/images/` exist, then run `python utils/save_data_array.py`.
3. Open one of the architecture-named notebooks in `notebooks/`. Set the notebook working directory to `notebooks/`.
4. Run all cells in order. The notebook trains a CNN and recurrent attention decoder, then generates predictions autoregressively.
5. Review the numeric-match accuracy, MAE, RMSE, R² and NSE. Results append to `output/<experiment>/<experiment>_results.csv`. Checkpoints use the same experiment prefix.
6. For a new experiment, use an architecture-based name and a distinct VERSION. Record seed, configuration and evaluation method alongside results.

Historical CSV measurements are retained. Read the evaluation limits in the root README before interpreting or quoting them.
