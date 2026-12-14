$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$AsrPath = Join-Path $Root "models\asr\kotoba-whisper-v2.2"
$PunctuationPath = Join-Path $Root "models\punctuation\pcs_47lang"
$DiarizationRoot = Join-Path $Root "models\diarization"
$DiarizationPipelinePath = Join-Path $DiarizationRoot "speaker-diarization-3.1"
$DiarizationSegmentationPath = Join-Path $DiarizationRoot "segmentation-3.0"
$DiarizationEmbeddingPath = Join-Path $DiarizationRoot "wespeaker-voxceleb-resnet34-LM"
$JapaneseSegmentationPath = Join-Path $DiarizationRoot "callhome-jpn"

function Invoke-Python {
    & $Python @args
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE."
    }
}

if (-not (Test-Path $Python)) {
    throw "Run scripts/setup.ps1 before downloading models."
}

Invoke-Python -m pip install "huggingface-hub>=0.26,<1"

$Token = Invoke-Python -c "from huggingface_hub import get_token; print(get_token() or '')"
if ([string]::IsNullOrWhiteSpace($Token)) {
    throw @"
Kotoba v2.2 diarization needs a Hugging Face token during setup.
Accept the terms at:
  https://huggingface.co/pyannote/segmentation-3.0
  https://huggingface.co/pyannote/speaker-diarization-3.1
Then run 'hf auth login' or set HF_TOKEN and rerun this script.
"@
}

Invoke-Python -c "from huggingface_hub import snapshot_download; snapshot_download('kotoba-tech/kotoba-whisper-v2.2', local_dir=r'$AsrPath')"
Invoke-Python -c "from huggingface_hub import snapshot_download; snapshot_download('anchor-flux/punct-pcs-47lang', local_dir=r'$PunctuationPath')"
Invoke-Python -c "from huggingface_hub import snapshot_download; snapshot_download('pyannote/speaker-diarization-3.1', local_dir=r'$DiarizationPipelinePath', token=True)"
Invoke-Python -c "from huggingface_hub import snapshot_download; snapshot_download('pyannote/segmentation-3.0', local_dir=r'$DiarizationSegmentationPath', token=True)"
Invoke-Python -c "from huggingface_hub import snapshot_download; snapshot_download('pyannote/wespeaker-voxceleb-resnet34-LM', local_dir=r'$DiarizationEmbeddingPath', token=True)"
Invoke-Python -c "from huggingface_hub import snapshot_download; snapshot_download('diarizers-community/speaker-segmentation-fine-tuned-callhome-jpn', local_dir=r'$JapaneseSegmentationPath')"

Write-Host "Kotoba ASR, punctuation, and diarization models downloaded under models/."
