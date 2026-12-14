$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

function Invoke-Python {
    & $VenvPython @args
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE."
    }
}

if (-not (Test-Path $VenvPython)) {
    py -3.11 -m venv (Join-Path $Root ".venv")
}

Invoke-Python -m pip install --upgrade pip
Invoke-Python -m pip install "setuptools<81" wheel
Invoke-Python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
Invoke-Python -m pip install -e "${Root}[asr,dev]"

Write-Host "Environment ready. Activate it with: .\.venv\Scripts\Activate.ps1"
