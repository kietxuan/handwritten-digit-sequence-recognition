# TensorFlow 2.10 GPU on native Windows

This project uses a separate Conda environment at `.venv-tf210` with Python 3.10, TensorFlow 2.10.1, Keras 2.10, CUDA Toolkit 11.2 and cuDNN 8.1. The existing Python 3.11 `.venv` is preserved. Do not install the new requirements into that older environment.

## Open the notebook

Open PowerShell in the project folder and run the GPU check.

```powershell
.\scripts\Start-TF210.ps1 -Mode Check
```

The output must include the NVIDIA GPU name, a matrix probe placed on `GPU:0`, and `GPU check passed`.

To open JupyterLab in the correct environment, run the following command.

```powershell
.\scripts\Start-TF210.ps1 -Mode Notebook
```

Open the local URL printed by Jupyter. Open `notebooks/cnn_bigru_attention.ipynb`, select **Prj3 TF 2.10 GPU**, restart the kernel and run all cells. In VS Code, select the same kernel, or select `.venv-tf210/python.exe` as the interpreter.

## Run without Jupyter

```powershell
.\scripts\Start-TF210.ps1 -Mode Train -Notebook cnn_bigru_attention.ipynb -Epochs 20 -BatchSize 64
```

The other notebook choices are `cnn_bilstm_attention.ipynb`, `cnn_lstm_attention.ipynb` and `crnn_architecture_comparison.ipynb`. The last notebook contains the current two-block CNN/BiGRU experiment. Its model module also retains earlier GRU and BiLSTM variants.

The notebook defaults retain your 20-epoch setting. BiGRU and architecture comparison retain batch size 64. BiLSTM and LSTM retain batch size 32. If GPU memory is insufficient, use batch size 32 or 16. For a float32 comparison, add `-Float32` to the command.

To use the environment from a PowerShell session, dot-source the activation helper.

```powershell
. .\scripts\Use-TF210.ps1
python scripts/check_gpu.py
```

The launcher puts the environment's CUDA DLL directory on the process PATH. The registered kernel has the same DLL settings, and the GPU helper also registers `Library/bin` with Python's Windows DLL loader.

## Recreate the environment

The installed environment uses conda-forge packages. From the project root, an equivalent installation is described by `environment-tf210.yml`.

```powershell
conda env create --prefix .venv-tf210 --file environment-tf210.yml
```

The original Python 3.11 dependency snapshot is kept in `docs/requirements-original-python311.txt`. `requirements.txt` now points to `requirements-tf210.txt` for the native GPU environment.

## GPU and training changes

- The first code cell requires a visible TensorFlow GPU and verifies placement using a small matrix operation.
- GPU memory growth is enabled before model creation. Mixed precision defaults to `mixed_float16`, and output softmax layers use float32.
- Training arrays stay on the CPU and are transferred in prefetched batches. PAD weights use float32.
- Each run saves the best validation checkpoint. The notebook reloads it before prediction, including when the run reaches its epoch limit.
- Autoregressive inference uses bounded batches and retains the final generated token. No test labels are fed into the decoder.
- Seed 42 is recorded. GPU execution can still be nondeterministic.
- The model architectures, 70/15/15 split, learning rate, early stopping and current epoch settings are retained.

TensorFlow/Keras versions and precision policy differ from the historical experiments, so new values should be reported as a new run.

## Output files

Each run saves to `output/<experiment>/runs/<UTC timestamp>/`. Historical result CSV files are not overwritten.

| File | Contents |
| --- | --- |
| `config.json` | GPU, package versions, precision policy, seed and requested settings |
| `best.keras` | Best validation checkpoint. In Keras 2.10 this uses the legacy HDF5 format despite the filename extension |
| `history.csv` | History recorded at each epoch |
| `history_summary.csv` | History exported when evaluation finishes |
| `predictions.csv` | Reference strings, predicted strings, exact correctness and END flags |
| `results.csv`, `results.json` | Final metrics and experiment metadata |

`Sequence_Accuracy` is exact string equality. `Numeric_Match_Accuracy` retains the earlier numeric-equality definition. `CER` is total character edit distance divided by the number of reference characters. MAE, RMSE, R² and NSE are retained for the coursework. `End_Token_Rate` records whether END was generated within the decoding horizon.

Labels are loaded as strings from `datasets/labels.csv`, preserving leading zeroes, and checked against `labels.npy` for row alignment. If the CSV is missing, the run warns that leading zeroes lost in the numeric cache cannot be recovered. Read prediction CSV files with string dtypes when using other software.

New results have `Evaluation=exact_string_and_numeric_v2`, making the changed metric definition explicit.

## Small verification commands

```powershell
. .\scripts\Use-TF210.ps1
python -m unittest discover -s tests -v
python scripts/smoke_gpu.py
```

The synthetic check runs one tiny epoch for each of the six existing architecture definitions and tests checkpoint reload. It does not measure recognition accuracy on the dataset. Full training remains a separate action.

## Reference

[TensorFlow installation documentation](https://www.tensorflow.org/install/pip) identifies TensorFlow 2.10 as the last release with native Windows GPU support and specifies CUDA 11.2 and cuDNN 8.1 for this setup.

## Verified local setup

The installed native environment was checked on an NVIDIA GeForce RTX 4060 Laptop GPU with Python 3.10.22, TensorFlow 2.10.1, Keras 2.10.0, CUDA 11.2.2 and cuDNN 8.1.0.77. All six architecture factories completed a tiny synthetic epoch. Eight decoding/label tests and pip dependency checks passed. The registered Jupyter kernel also executed GPU setup and loaded the real image cache successfully.

The checks emitted an unavailable `ptxas.exe` message, followed by successful compilation through the NVIDIA driver. TensorFlow 2.10 also emitted graph cost estimation warnings for attention softmax operations. These messages did not stop the verified synthetic runs. Actual recognition metrics still require a full dataset run.
