param(
    [ValidateSet('Notebook', 'Check', 'Train')][string]$Mode = 'Notebook',
    [ValidateSet('cnn_bigru_attention.ipynb', 'cnn_bilstm_attention.ipynb', 'cnn_lstm_attention.ipynb', 'crnn_architecture_comparison.ipynb')]
    [string]$Notebook = 'cnn_bigru_attention.ipynb',
    [ValidateRange(1, 10000)][int]$Epochs = 20,
    [ValidateRange(1, 4096)][int]$BatchSize = 64,
    [switch]$Float32
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Use-TF210.ps1')
$tfPython = Join-Path $tfEnvironment 'python.exe'
if ($Mode -eq 'Check') {
    & $tfPython (Join-Path $PSScriptRoot 'check_gpu.py')
} elseif ($Mode -eq 'Train') {
    $trainingArgs = @((Join-Path $PSScriptRoot 'run_gpu.py'), '--notebook', $Notebook, '--epochs', "$Epochs", '--batch-size', "$BatchSize")
    if ($Float32) { $trainingArgs += '--float32' }
    & $tfPython @trainingArgs
} else {
    & $tfPython -m jupyterlab --notebook-dir $tfProjectRoot --no-browser
}
if ($LASTEXITCODE -ne 0) { throw 'The command failed. Read the error above and docs/GPU_RUN.md.' }
