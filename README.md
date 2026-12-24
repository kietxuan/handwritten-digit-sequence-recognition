# Handwritten Digit Sequence Recognition

Recognize up to eight handwritten digits from a grayscale image using a CNN encoder, a recurrent decoder and additive attention. This repository reorganizes the existing Prj3 group coursework into a standalone project.

## Dataset and workflow

The original experiments use the [MNIST Multi-Digit Regression Dataset](https://www.kaggle.com/datasets/youssef019/mnist-multi-digit-regression-dataset). Saved notebook output reports 60,000 images of shape `(28, 224, 1)`. The split uses 42,000 training, 9,000 validation and 9,000 test examples with `random_state=42`.

The decoder uses digit tokens 0–9 and PAD, START and END tokens. Training uses teacher forcing with PAD sample weights. Evaluation generates digits autoregressively without feeding test labels to the decoder.

## Experiments

| Notebook | Architecture | Saved best accuracy |
| --- | --- | --- |
| `notebooks/cnn_bigru_attention.ipynb` | Three CNN blocks, 56 horizontal positions, BiGRU encoder and GRU decoder | 99.33% |
| `notebooks/cnn_bilstm_attention.ipynb` | Three CNN blocks, eight position groups, BiLSTM encoder and LSTM decoder | 99.23% |
| `notebooks/cnn_lstm_attention.ipynb` | Three CNN blocks, 28 horizontal positions, LSTM encoder and decoder | 99.21% |
| `notebooks/crnn_architecture_comparison.ipynb` | Current notebook contains a two-block CNN and BiGRU encoder with GRU decoder. The model module also retains earlier GRU and BiLSTM variants | 99.11% across the retained historical rows |

These values come from existing CSV files, which retain all recorded runs. They were not regenerated during repository preparation. The column `Sequence_Accuracy` compares numeric values after conversion to floats. It does not establish exact string accuracy, preserve leading zeroes or check END-token correctness. The architecture comparison has historical Model/Version mismatches, documented in `docs/CHANGELOG.md`.

## Run locally

Use Python 3.11, matching the original `.python-version`. The original dependency snapshot is retained in `requirements.txt` and has not been reinstalled and verified as a complete environment.

Run these commands from the repository root.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python utils/kaggle_download.py
python utils/save_data_array.py
python -m pip install jupyterlab
python -m jupyterlab
```

If Kaggle requests authentication, configure access for the dataset. Before preprocessing, confirm that `datasets/labels.csv` and `datasets/images/` exist. If the download creates a nested directory, place those two items at these paths.

Open a notebook under `notebooks/` with its working directory set to that folder, then run its cells in order. Results and `.keras` files are written under the corresponding `output/<experiment>/` directory. The image cache alone is approximately 1.5 GB. Creating training and test arrays requires additional memory.

## Structure

```text
handwritten-digit-sequence-recognition/
  notebooks/       training and autoregressive evaluation
  models/          reusable architecture definitions
  utils/           dataset download and array preparation
  output/          historical result CSV files
  docs/            requirements, attribution and change history
  requirements.txt original dependency snapshot
```

Model factories in `models/` can be imported separately. The notebooks retain their original inline architecture definitions so the existing experimental workflow remains recognizable.

## Evaluation limits

- Preprocessing converts labels to integers. Leading zeroes are lost if present in the source labels. Exact OCR evaluation would need string labels and a new evaluation run.
- Autoregressive decoding retains the generated digit positions but discards the final END prediction. No END-token success rate is recorded.
- R² and NSE use the same formula here. High values do not independently establish character recognition quality. MAE and RMSE can be dominated by errors in high-value digits.
- No duplicate audit, repeated-seed benchmark, CER, real-image evaluation or deployed service is included.
- The raw dataset, local virtual environment, Git history and trained model files are excluded from this standalone copy. Existing CSV results are included. Notebook outputs were cleared to avoid presenting old paths and logs as a new run.

See `docs/ATTRIBUTION.md` for the original experiment names and group attribution. Confirm individual contributions before writing first-person CV claims.
