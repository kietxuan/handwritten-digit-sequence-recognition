# Handwritten Digit Sequence Recognition

Recognize up to eight handwritten digits from a grayscale image using a CNN encoder, a recurrent decoder and additive attention. This repository reorganizes the existing Prj3 group coursework into a standalone project.

## Dataset and workflow

The original experiments use the [MNIST Multi-Digit Regression Dataset](https://www.kaggle.com/datasets/youssef019/mnist-multi-digit-regression-dataset). Saved notebook output reports 60,000 images of shape `(28, 224, 1)`. The split uses 42,000 training, 9,000 validation and 9,000 test examples with `random_state=42`.

The decoder uses digit tokens 0–9 and PAD, START and END tokens. Training uses teacher forcing with PAD sample weights. Evaluation generates digits autoregressively without feeding test labels to the decoder.

## Completed GPU experiments

Four experiments were completed using TensorFlow 2.10.1, Keras 2.10.0 and mixed precision on an NVIDIA GeForce RTX 4060 Laptop GPU. Each model ran for 20 epochs with seed 42 and the same 42,000/9,000/9,000 train/validation/test split. The lowest-validation-loss checkpoint was reloaded before autoregressive evaluation.

| Model | Exact sequence accuracy | CER | Correct test sequences | Best epoch | Parameters |
| --- | --- | --- | --- | --- | --- |
| [CNN + LSTM attention](notebooks/cnn_lstm_attention.ipynb) | 99.1556% | 0.00144433 | 8,924/9,000 | 16 | 1,214,413 |
| [CNN + BiGRU attention](notebooks/cnn_bigru_attention.ipynb) | 99.0222% | 0.00165066 | 8,912/9,000 | 16 | 312,653 |
| [CNN + BiLSTM attention](notebooks/cnn_bilstm_attention.ipynb) | 98.7333% | 0.00213836 | 8,886/9,000 | 19 | 719,725 |
| [Two-block CNN + BiGRU attention](notebooks/crnn_architecture_comparison.ipynb) | 98.6111% | 0.00238220 | 8,875/9,000 | 17 | 320,685 |

CER is a ratio, with lower values indicating fewer character edits. The LSTM run has the highest exact sequence accuracy in these four runs. Its CER of 0.00144433 is approximately 0.1444%.

The notebook outputs are retained. [The summary CSV](output/gpu_results_summary.csv) links each row to its run directory. Each run includes configuration, training history, predictions and detailed CSV/JSON metrics. The saved predictions were checked against the fixed test labels, and recomputed metrics agree with both the result files and displayed notebook output. Best-epoch values agree with the validation-loss history. No training was repeated during this audit.

These are single-seed, single-split measurements. They do not establish performance on real photographs, other datasets or repeated runs. Checkpoint binaries and dataset arrays remain local and are ignored by Git.

## Historical numeric-match experiments

| Notebook | Architecture | Saved best accuracy |
| --- | --- | --- |
| `notebooks/cnn_bigru_attention.ipynb` | Three CNN blocks, 56 horizontal positions, BiGRU encoder and GRU decoder | 99.33% |
| `notebooks/cnn_bilstm_attention.ipynb` | Three CNN blocks, eight position groups, BiLSTM encoder and LSTM decoder | 99.23% |
| `notebooks/cnn_lstm_attention.ipynb` | Three CNN blocks, 28 horizontal positions, LSTM encoder and decoder | 99.21% |
| `notebooks/crnn_architecture_comparison.ipynb` | Current notebook contains a two-block CNN and BiGRU encoder with GRU decoder. The model module also retains earlier GRU and BiLSTM variants | 99.11% across the retained historical rows |

These values come from existing CSV files, which retain all recorded runs. They were not regenerated during repository preparation. The column `Sequence_Accuracy` compares numeric values after conversion to floats. It does not establish exact string accuracy, preserve leading zeroes or check END-token correctness. The architecture comparison has historical Model/Version mismatches, documented in `docs/CHANGELOG.md`.

## Run on an NVIDIA GPU on Windows

Use the isolated Python 3.10 / TensorFlow 2.10.1 environment described in [GPU instructions](docs/GPU_RUN.md). Native Windows GPU execution requires TensorFlow 2.10 or earlier. The original Python 3.11 environment is retained separately.

```powershell
.\scripts\Start-TF210.ps1 -Mode Check
.\scripts\Start-TF210.ps1 -Mode Notebook
```

Select the **Prj3 TF 2.10 GPU** kernel, restart the kernel and run the notebook. For a direct training run, use the following command.

```powershell
.\scripts\Start-TF210.ps1 -Mode Train -Notebook cnn_bigru_attention.ipynb -Epochs 20 -BatchSize 64
```

The four notebooks require a visible GPU by default. New runs preserve string labels and report exact sequence accuracy and CER alongside numeric-match accuracy. New checkpoints and results are saved under `output/<experiment>/runs/<UTC timestamp>/`. Historical result CSV files remain unchanged.

The root `requirements.txt` targets the new Python 3.10 environment. The original dependency snapshot is retained in `docs/requirements-original-python311.txt`. Do not install the old snapshot into the GPU environment.

The image cache alone is approximately 1.5 GB. Training and validation arrays require additional host memory. Close old notebook kernels before starting a fresh experiment if they still hold earlier dataset copies.

## Structure

```text
handwritten-digit-sequence-recognition/
  notebooks/       training and autoregressive evaluation
  models/          reusable architecture definitions
  utils/           dataset download and array preparation
  output/          historical CSVs and verified GPU run reports
  docs/            requirements, attribution and change history
  requirements.txt Python 3.10 native GPU dependencies
```

Model factories in `models/` can be imported separately. The notebooks retain their original inline architecture definitions so the existing experimental workflow remains recognizable.

## Evaluation and execution limits

- The completed GPU runs load reference labels as CSV strings, preserving leading zeroes. The numeric cache is checked for row alignment. Historical CSV measurements used numeric equality and should be interpreted separately.
- New decoding retains the final generated token and records END-token generation. Historical measurements did not record END-token success.
- R² and NSE use the same formula here. MAE and RMSE can be dominated by errors in high-value digits, so exact sequence accuracy and CER are the primary recognition metrics.
- The fixed test split is shared by all four completed runs. No duplicate audit, repeated-seed benchmark, external image evaluation or deployed service is included.
- Splitting currently materializes NumPy image arrays in host RAM. Together with the 1.5 GB cache and TensorFlow runtime, this can require several GB of free system memory. Close unused notebook kernels before another run. GPU availability alone does not prevent a host MemoryError.
- Local environments, datasets and trained `.keras` files are ignored by Git. Completed notebook output and text result artifacts are included in this publication.

See `docs/ATTRIBUTION.md` for the original experiment names and group attribution. Individual CV claims should reflect each contributor's actual work.
