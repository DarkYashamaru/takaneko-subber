# MVP: Japanese Idol Subtitle Pipeline

## Summary

This MVP is a focused version of `PLAN.md` for translating Japanese idol streams, interviews, variety clips, and similar long-form fan content into English `.srt` subtitle files.

The first working product is a local, command-line pipeline:

```text
video/audio input
  -> 16 kHz mono WAV + audio chunks
  -> Japanese transcription with global timestamps
  -> English subtitle translation
  -> validated UTF-8 .srt
```

The MVP keeps the proven core of the broader plan and removes autonomous AI-agent workflows, optional reviewer loops, muxing, burn-in delivery, web UI, checkpoint resume, batch processing, model downloading, diarization, and resource dashboards.

## Japanese-First Tooling

Prefer tools that are proven to work well with Japanese speech and Japanese-to-English translation.

| Stage | Default Tool | Why |
|---|---|---|
| Audio prep | `ffmpeg` | Mature, local, reliable audio extraction and slicing |
| Japanese ASR | `kotoba-tech/kotoba-whisper-v2.0-faster` via `faster-whisper` | Japanese-focused Whisper derivative with CTranslate2-compatible weights |
| ASR fallback | `large-v3` via `faster-whisper` | Broad multilingual fallback if Kotoba weights are unavailable |
| Translation | Local Qwen instruct GGUF via `llama.cpp` / `llama-cpp-python` | Local instruction-following model with strong multilingual and JSON-following behavior |
| Subtitle writing | `python-srt` | Standard SRT parsing and serialization |

References:

- [Kotoba-Whisper v2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0)
- [Kotoba faster-whisper weights](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0-faster)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)

## Scope

### In Scope

- Single input video or audio file.
- Japanese source speech.
- English subtitle output.
- Local/offline execution after model setup.
- FFmpeg extraction to 16 kHz mono WAV.
- Silence-aware chunking with hard-cut fallback.
- Japanese transcription with global timestamps.
- Batched local translation with strict 1:1 subtitle mapping.
- UTF-8 `.srt` writing and validation.
- Unit tests for every stage contract.
- One end-to-end integration test using mocked or deterministic transcription and translation.

### Out Of Scope

- AI agent orchestration, autonomous reviewer agents, or cross-stage agent escalation.
- Soft-muxing subtitles into video files.
- Hard-burning subtitles into video files.
- Web UI or progress dashboard.
- Speaker diarization.
- Resume/checkpoint support.
- Multi-video batch mode.
- Automatic model download commands.
- GPU/resource dashboards.
- Human subtitle editing workflow.

## Data Contracts

All stage boundaries use small typed records so each stage can be tested independently.

```python
@dataclass(frozen=True)
class Chunk:
    path: Path
    t_offset: float
    duration: float

@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str

@dataclass(frozen=True)
class TranslatedSegment:
    start: float
    end: float
    source_text: str
    translated_text: str
```

Rules:

- `Chunk.t_offset`, `Segment.start`, and `Segment.end` are seconds.
- `Segment` timestamps are global before leaving transcription.
- Translation must preserve the exact segment count.
- Translation must not change timestamps.
- Empty subtitle text is invalid.
- Output is always UTF-8.

## Pipeline Stages

### 1. Preprocess

Input: a video or audio file path.

Output: `list[Chunk]`, where each chunk points to a WAV file with its global offset and duration.

Behavior:

- Use FFmpeg to extract source audio to 16 kHz mono WAV.
- Detect silence with `silencedetect`.
- Split near target chunk boundaries at a nearby silence point.
- If no acceptable silence point exists, hard-cut at the target duration.
- Preserve chunk offset continuity with no gaps or overlaps beyond millisecond rounding.
- Process very short inputs as a single chunk.

### 2. Transcribe Japanese

Input: `list[Chunk]`.

Output: chronological `list[Segment]` with global timestamps and Japanese text.

Behavior:

- Use `kotoba-tech/kotoba-whisper-v2.0-faster` through `faster-whisper`.
- Configure transcription with `language="ja"` and `condition_on_previous_text=False`.
- Allow `large-v3` as a configured fallback only when Kotoba weights are unavailable.
- Convert every chunk-local timestamp to global time with `chunk.t_offset + local_time`.
- Filter blank or whitespace-only segments.
- Validate chronological order and `start < end`.
- Warn on language mismatch, but do not route away from Japanese in the MVP.

Neutral implementation name: `JapaneseTranscriber`.

### 3. Translate To English

Input: `list[Segment]`.

Output: `list[TranslatedSegment]`.

Behavior:

- Use a local Qwen instruct GGUF model through `llama.cpp` or `llama-cpp-python`.
- Process batches of 10 to 12 segments.
- Send numbered Japanese input lines and require a JSON array response.
- Require exactly one English translation for each input segment.
- On malformed JSON or line-count mismatch, retry the batch once with stricter instructions.
- If the retry still fails, fall back to line-by-line translation for that batch.
- Preserve timestamps and source text exactly.
- Keep the tone natural for idol streams and interviews: casual, fan-facing, warm, and readable.
- Preserve idol names, group names, member nicknames, honorific nuance, song titles, catchphrases, jokes, and fandom terms unless a clear English equivalent is known.
- Avoid adding explanations, translator notes, or content not present in the source segment.

Neutral implementation name: `LocalTranslator`.

### 4. Serialize And Validate

Input: `list[TranslatedSegment]`.

Output: validated UTF-8 `.srt`.

Behavior:

- Convert float seconds to SRT timestamps with millisecond precision.
- Write continuous 1-based subtitle indices.
- Use translated English text as the subtitle body.
- Validate before reporting success:
  - index continuity
  - non-empty subtitle bodies
  - valid timestamp ordering
  - millisecond precision
  - unchanged segment count
  - UTF-8 readability

Neutral implementation name: `SubtitleWriter`.

## Configuration Defaults

The MVP should start with a small config surface.

```toml
[audio]
sample_rate = 16000
channels = 1

[chunking]
target_duration_seconds = 600
silence_db = -35
silence_min_duration = 0.5

[transcription]
model = "kotoba-tech/kotoba-whisper-v2.0-faster"
fallback_model = "large-v3"
language = "ja"
device = "cuda"
compute_type = "float16"
condition_on_previous_text = false

[translation]
model_path = "models/qwen2.5-7b-instruct-q4_k_m.gguf"
comparison_model_path = "models/C3TR-Adapter-Q3_k_m.gguf"
source_language = "Japanese"
target_language = "English"
batch_size = 12
temperature = 0.1
top_p = 0.9
context_size = 4096
gpu_layers = "all"
fit = false
flash_attention = true
cache_type_k = "q8_0"
cache_type_v = "q8_0"
max_chars_per_line = 42
max_lines_per_block = 2

[output]
encoding = "utf-8"
```

## CLI Shape

The MVP needs one command:

```bash
takaneko-subber translate --input input.mp4 --output subtitles.srt --config config.toml
```

Required behavior:

- Load config defaults.
- Apply CLI overrides for input, output, model path, device, and compute type.
- Run stages in order through `pipeline.run()`.
- Print a concise success summary with output path, segment count, and elapsed time.
- On failure, print the failed stage and preserve temp files for inspection.

## Test Plan

Tests must confirm the input and output contract for each stage. Unit tests should mock subprocesses and model inference.

### Preprocess Tests

- Builds the expected FFmpeg command for 16 kHz mono WAV extraction.
- Returns chunk paths under the temp directory.
- Records continuous `t_offset` values.
- Selects a silence point near the target boundary when available.
- Uses hard-cut fallback when no silence is available.
- Produces a single chunk for a very short input.

### Transcription Tests

- Passes `language="ja"` and `condition_on_previous_text=False` to `faster-whisper`.
- Converts local chunk timestamps to global timestamps.
- Filters blank or whitespace-only segments.
- Preserves Japanese source text.
- Returns segments in chronological order.
- Raises or reports validation failure for non-advancing timestamps.

### Translation Tests

- Builds a prompt with numbered Japanese source lines.
- Parses a valid JSON array response.
- Preserves exact 1:1 segment mapping.
- Preserves `start`, `end`, and `source_text` exactly.
- Retries on malformed JSON.
- Falls back to line-by-line translation after repeated JSON or count mismatch failure.
- Includes fixture cases for idol names, nicknames, honorifics, song titles, jokes, and casual stream speech.

### Serialization Tests

- Converts seconds to SRT timestamps with millisecond precision.
- Writes continuous 1-based indices.
- Rejects empty translated text.
- Rejects invalid timestamp ordering.
- Writes UTF-8 output safely for Japanese source text and English translation text.
- Round-trips the generated `.srt` through an SRT parser.

### Integration Test

- Use a synthetic short Japanese fixture or generated sine/silence audio fixture.
- Mock or fake transcription and translation deterministically.
- Run the full pipeline from input path to `.srt`.
- Compare the generated `.srt` with a known-good expected file.
- Assert that stage counts match: chunks produced, segments transcribed, translated segments written.

## Acceptance Criteria

The MVP is complete when:

- A user can run one command against a Japanese input file and receive a valid English `.srt`.
- The pipeline works fully locally after dependencies and model files are present.
- Each stage has tests proving its input and output contract.
- Translation never silently drops, merges, or reorders subtitles.
- Subtitle timestamps remain globally correct from transcription through output.
- The implementation contains no autonomous AI-agent workflow, reviewer agent, or re-transcription escalation loop.

## Assumptions

- The MVP target is Japanese speech to English subtitles.
- Local ASR and local translation models are core dependencies, even though autonomous AI agents are excluded.
- Model files are user-managed for MVP and are not downloaded by the CLI.
- The reference environment uses an RTX 3060 Ti. ASR and translation default to
  CUDA, run sequentially, and keep every translation-model layer in VRAM.
- SRT-only output is enough for the first usable version.
