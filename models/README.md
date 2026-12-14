# Local Models

This directory contains user-managed model weights and is not populated by the
application.

Expected layout:

```text
models/
  asr/kotoba-whisper-v2.2/
  diarization/
    speaker-diarization-3.1/
    segmentation-3.0/
    wespeaker-voxceleb-resnet34-LM/
    callhome-jpn/
  punctuation/pcs_47lang/
  qwen2.5-7b-instruct-q4_k_m.gguf
  C3TR-Adapter-Q3_k_m.gguf
```

Expected translation models:

- `qwen2.5-7b-instruct-q4_k_m.gguf`: default translator. It is the stronger
  choice for strict JSON batches and general instruction following.
- `C3TR-Adapter-Q3_k_m.gguf`: Japanese-English specialist used for comparison
  tests. It requires its documented custom prompt template.

Large model files are excluded from version control. Run
`scripts/download-models.ps1` after `scripts/setup.ps1` to fetch the ASR,
punctuation, and diarization snapshots explicitly. Kotoba v2.2 requires access
to the gated `pyannote/segmentation-3.0` and
`pyannote/speaker-diarization-3.1` repositories. Accept both model agreements,
then either run `hf auth login` or set `HF_TOKEN` before downloading. Normal
pipeline execution is offline and never downloads a model.
