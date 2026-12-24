# Dot-source this script to use the isolated native Windows GPU environment.
$tfProjectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$tfEnvironment = Join-Path $tfProjectRoot '.venv-tf210'
if (-not (Test-Path -LiteralPath (Join-Path $tfEnvironment 'python.exe'))) {
    throw 'The .venv-tf210 environment is missing. See docs/GPU_RUN.md.'
}
$env:PATH = "$tfEnvironment;$tfEnvironment\Library\mingw-w64\bin;$tfEnvironment\Library\usr\bin;$tfEnvironment\Library\bin;$tfEnvironment\Scripts;$env:PATH"
$env:CONDA_PREFIX = $tfEnvironment
$env:PYTHONNOUSERSITE = '1'
$env:TF_FORCE_GPU_ALLOW_GROWTH = 'true'
Write-Output "Using $tfEnvironment\python.exe"
