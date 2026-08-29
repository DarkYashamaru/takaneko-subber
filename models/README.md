# Local Models

This directory contains user-managed model weights and is not populated by the
application.

Expected translation models:

- `qwen2.5-7b-instruct-q4_k_m.gguf`: default translator. It is the stronger
  choice for strict JSON batches and general instruction following.
- `C3TR-Adapter-Q3_k_m.gguf`: Japanese-English specialist used for comparison
  tests. It requires its documented custom prompt template.

Future ASR weights that need an explicit local path belong under `asr/`.
Large model files are excluded from version control.

