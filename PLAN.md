# Video-to-Subtitles Pipeline — Project Plan

## Overview

An end-to-end CLI pipeline that translates long-form video content into `.srt` subtitle files without speech-drift, hallucination loops, or timing errors. It combines offset-based silence chunking, local Whisper transcription, batched Qwen 2.5 translation via llama.cpp, and standard SRT serialization.

### Goals
- Produce accurate, correctly timed subtitle files for videos of arbitrary length.
- Avoid common LLM hallucination patterns (repetition loops, drift across chunk boundaries).
- Keep all processing fully local — no external API calls.
- Support both soft-mux (subtitle track) and hard-burn delivery.

---

## Data Flow

```
[ Video File ]
      │
      ▼
┌─────────────────────────────────────────┐
│ Stage 1 · Pre-Processing (FFmpeg)        │
│  • Extract 16 kHz mono WAV              │
│  • Silence detection (silencedetect)    │
│  • Slice into ~10-min audio chunks      │
│  • Record t_offset per chunk (seconds)  │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│ Stage 2 · Transcription (faster-whisper) │
│  • Per-chunk inference with VAD          │
│  • condition_on_previous_text = False    │
│  • t_global = t_offset + t_local        │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│ Stage 3 · Translation (Qwen 2.5 / GGUF) │
│  • Sliding batches of 10–15 segments    │
│  • Structured JSON prompt               │
│  • 1:1 line mapping enforced            │
│  • Fallback: line-by-line on mismatch   │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│ Stage 4 · Serialization (python-srt)    │
│  • float → timedelta conversion         │
│  • srt.Subtitle assembly                │
│  • UTF-8 .srt output                    │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│ Stage 5 · Delivery (FFmpeg)             │
│  • Structure validation                 │
│  • Soft-mux into MKV/MP4 or burn-in    │
└─────────────────────────────────────────┘
```

---

## Technology Stack

| Component | Library / Tool | Version | Role |
|---|---|---|---|
| Audio extraction | `ffmpeg` (subprocess) | 4.4+ | WAV extraction, silence detection, muxing |
| Transcription | `faster-whisper` | 0.10.0+ | Local STT with VAD |
| Translation | `llama-cpp-python` | 0.2.0+ | Local LLM inference |
| Subtitle I/O | `python-srt` | 1.1.0+ | SRT parsing and serialization |
| Language detection | `langdetect` | 1.0.9+ | Source language validation |
| Orchestration | Python | 3.11+ | Pipeline glue, CLI |
| Config | `pydantic` | 2.0+ | Settings validation |
| TOML parsing | `tomllib` | Built-in (3.11+) | Config file reading |
| Logging | `loguru` | 0.7.0+ | Structured run logs |
| CLI | `typer` | 0.9.0+ | Command-line interface |
| Testing | `pytest` + `pytest-mock` | 7.0+ | Unit and integration tests |
| Progress bars | `tqdm` | 4.64.0+ | Progress reporting |
| Resource monitoring | `psutil` | 5.9.0+ | System memory and disk monitoring |
| GPU monitoring | `nvidia-ml-py` | 11.5.0+ | GPU memory and utilization monitoring |

---

## Project Structure

```
video-to-subtitles/
├── PLAN.md
├── README.md
├── pyproject.toml                    # Project metadata + dependencies (PEP 517)
├── config.toml                       # User-facing runtime defaults
├── .gitignore
│
├── models/                           # GGUF model storage — gitignored, user-managed
│   └── .gitkeep
│
├── src/
│   └── video_to_subtitles/
│       ├── __init__.py
│       │
│       ├── cli.py                    # Typer CLI entry point; parses args, loads config
│       ├── pipeline.py               # Single orchestrator: run(config) -> Path
│       ├── config.py                 # Pydantic Settings + all nested sub-models
│       ├── types.py                  # Shared dataclasses: Chunk, Segment, TranslatedSegment
│       └── exceptions.py             # All custom exception classes
│       │
│       ├── preprocessing/            # Stage 1 — audio prep & chunking
│       │   ├── __init__.py
│       │   ├── audio.py              # extract_audio(video_path, out_wav) -> Path
│       │   └── chunker.py            # detect_silence(), slice_chunks() -> list[Chunk]
│       │
│       ├── transcription/            # Stage 2 — local STT
│       │   ├── __init__.py
│       │   └── whisper.py            # transcribe_chunk(), transcribe_all() -> list[Segment]
│       │
│       ├── translation/              # Stage 3 — local LLM translation
│       │   ├── __init__.py
│       │   ├── llm.py                # LLMSession: loads GGUF, exposes complete()
│       │   ├── prompts.py            # build_batch_prompt(), build_single_prompt()
│       │   ├── quality_reviewer.py   # TranslationQualityReviewer: optional LLM quality spot-check
│       │   └── batcher.py            # TranslationAgent: sliding window + fallback logic
│       │
│       ├── serialization/            # Stage 4 — SRT assembly
│       │   ├── __init__.py
│       │   └── srt_writer.py         # to_timedelta(), build_subtitles(), write_srt()
│       │
│       └── delivery/                 # Stage 5 — output & muxing
│           ├── __init__.py
│           └── muxer.py              # validate_srt(), soft_mux(), burn_subtitles()
│
├── tests/
│   ├── conftest.py                   # Shared fixtures: tmp dirs, mock Chunk/Segment data
│   │
│   ├── unit/                         # Fast, isolated — mock all I/O and subprocesses
│   │   ├── preprocessing/
│   │   │   ├── test_audio.py         # FFmpeg command construction, error handling
│   │   │   └── test_chunker.py       # Silence parsing, fallback hard-cut logic
│   │   ├── transcription/
│   │   │   └── test_whisper.py       # Offset math, empty segment filtering
│   │   ├── translation/
│       │   │   ├── test_prompts.py       # Prompt structure, character limits
│       │   │   ├── test_quality_reviewer.py # Quality flagging logic, sampling strategies
│       │   │   ├── test_batcher.py       # Window construction, overlap deduplication
│       │   │   └── test_llm.py           # LLMSession mocking, JSON parse + mismatch fallback
│   │   └── serialization/
│   │       └── test_srt_writer.py    # timedelta math, index continuity, encoding
│   │
│   └── integration/                  # Slow, real I/O — requires FFmpeg on PATH
│       ├── test_pipeline.py          # Full end-to-end with synthetic audio
│       └── fixtures/
│           ├── sample.wav            # Short synthetic audio clip (committed)
│           └── expected.srt          # Known-good SRT output for regression
│
└── .coda/
    └── docs/
```

### Structural Rationale

| File / Module | Responsibility | Why it exists |
|---|---|---|
| `types.py` | Defines `Chunk`, `Segment`, `TranslatedSegment` dataclasses | Single source of truth for inter-stage data contracts; prevents circular imports |
| `exceptions.py` | `PipelineError`, `AudioExtractionError`, `ModelNotFoundError`, `TranslationError`, `MuxError` | Centralised exception hierarchy; importable from any module without coupling |
| `config.py` | Pydantic `Settings` with nested sub-models per stage | Decouples config loading from `cli.py`; each stage gets only its own sub-config |
| `pipeline.py` | Calls stage functions in order; manages temp dir lifecycle | Only file with full picture of the pipeline; easy to read end-to-end |
| `models/` | Gitignored directory for GGUF model files | Keeps large binary files out of `src/`; path referenced by `config.toml` |
| `tests/unit/` | Mocked, fast tests with no external deps | Run on every commit in CI; complete in seconds |
| `tests/integration/` | Real FFmpeg + fixture WAV; validates full pipeline | Run on demand or in nightly CI; guarded by `@pytest.mark.integration` |

### Data Flow Through Shared Types

```
Path (video)
  │
  ▼  [preprocessing]
list[Chunk]           Chunk(path: Path, t_offset: float, duration: float)
  │
  ▼  [transcription]
list[Segment]         Segment(start: float, end: float, text: str)
  │
  ▼  [translation]
list[TranslatedSegment]  TranslatedSegment(start: float, end: float,
  │                                        source_text: str, translated_text: str)
  ▼  [serialization]
Path (.srt file)
  │
  ▼  [delivery]
Path (muxed video or validated .srt)
```

### Data Consistency Validation

**Between stages:**
- **Preprocessing → Transcription**: Verify chunk files exist, duration matches expected, t_offset continuity
- **Transcription → Translation**: Check segment chronological order, no gaps > 2 seconds, text non-empty
- **Translation → Serialization**: Validate 1:1 mapping preserved, timestamps unchanged, text length reasonable
- **Serialization → Delivery**: Verify SRT file structure, index continuity, valid timecodes

**Within stages:**
- **Chunk boundaries**: Ensure no gaps or overlaps in t_offset sequence
- **Timestamp precision**: Maintain millisecond precision throughout pipeline
- **Text encoding**: UTF-8 consistency at all stages
- **Memory bounds**: Prevent unbounded data growth in any stage

---

## Implementation Phases

### Phase 1 — Project Scaffolding
- [ ] Initialize `pyproject.toml` with all dependencies pinned (PEP 517, `[project.scripts]` entry point).
- [ ] Create package skeleton: all `__init__.py` files, `models/.gitkeep`, `.gitignore`.
- [ ] **`types.py`** — Define all shared dataclasses:
  - `Chunk(path: Path, t_offset: float, duration: float)`
  - `Segment(start: float, end: float, text: str)`
  - `TranslatedSegment(start: float, end: float, source_text: str, translated_text: str)`
- [ ] **`exceptions.py`** — Define exception hierarchy:
  - `PipelineError` (base), `AudioExtractionError`, `ChunkingError`, `TranscriptionError`, `TranslationError`, `MuxError`, `ModelNotFoundError`, `ResourceError`
  - `TranscriptionError` subtypes: `RepetitionLoopError`, `SilentChunkError`, `InvalidAudioError`
  - `TranslationError` subtypes: `JSONParseError`, `LineCountMismatchError`, `QualityThresholdError`
  - `ValidationError`: SRT structure validation errors (missing indices, empty text, invalid timestamps)
- [ ] **`config.py`** — Pydantic `Settings` with nested sub-models:
  - `AudioSettings`, `ChunkingSettings`, `TranscriptionSettings`, `TranslationSettings`, `OutputSettings`
  - `load_config(path: Path) -> Settings` — reads `config.toml` via `tomllib`
- [ ] Set up `config.toml` with all defaults.
- [ ] Create `pytest` baseline: `conftest.py` with shared fixtures (`mock_chunk`, `mock_segment`, `tmp_wav`), `pytest.ini` markers (`unit`, `integration`).
- [ ] Write `README.md` with installation and usage instructions.

### Phase 2 — Pre-Processing Module (`preprocessing/`)
- [ ] **`audio.py`** — `extract_audio(video_path, output_wav) -> Path`
  - Calls `ffmpeg -i <input> -ac 1 -ar 16000 -vn <output.wav>`
  - Raises `AudioExtractionError` on non-zero exit.
- [ ] **`chunker.py`** — `detect_chunks(wav_path, target_duration, silence_db, silence_duration) -> list[Chunk]`
  - Runs `ffmpeg -af silencedetect=n=<db>:d=<dur>` and parses stdout.
  - Selects the silence interval closest to each `target_duration` boundary.
  - **Fallback**: if no silence found in a window, hard-cut at `target_duration`.
  - Slices audio into numbered chunk files, records `t_offset` per chunk.
  - Returns a list of `Chunk(path, t_offset, duration)` dataclass instances.

### Phase 3 — Transcription Module (`transcription/`)
- [ ] **`whisper.py`** — `WhisperAgent` class with `transcribe_chunk(chunk: Chunk, previous_segments: list[Segment]) -> list[Segment]`
  - **Input validation**: checks audio file readability, duration > 5s, RMS energy > silence_threshold.
  - **Context-aware prompting**: extracts last sentence from previous chunk's transcript for `initial_prompt`.
  - **Whisper inference**: runs with `vad_filter=True`, `condition_on_previous_text=False`.
  - **Output validation**: detects repetition loops (n-gram frequency > 30%), non-advancing timestamps, low word-count ratios.
  - **Recovery strategies**: retries with different beam_size/temperature for loops, checks for actual silence, retries with language hints for empty output.
  - **Offset math**: applies `t_global = chunk.t_offset + t_local` before returning.
- [ ] **`transcribe_all(chunks) -> list[Segment]`**
  - Iterates chunks sequentially, passing previous chunk's transcript for context.
  - Handles `TranscriptionError` with specific failure reasons for escalation.

### Phase 4 — Translation Module (`translation/`)
- [ ] **`llm.py`** — `LLMSession` class
  - Loads Qwen 2.5 GGUF via `llama_cpp.Llama`.
  - Exposes `complete(prompt: str) -> str` with configurable `n_ctx`, `temperature`, `top_p`.
  - Handles model load errors gracefully.
- [ ] **`prompts.py`** — `build_batch_prompt(segments: list[Segment], source_lang, target_lang) -> str`
  - Constructs a structured JSON prompt with numbered input lines.
  - System message enforces: 1:1 mapping, ≤37 chars/line, ≤2 lines/block, no filler.
- [ ] **`quality_reviewer.py`** — `TranslationQualityReviewer` class (optional)
  - `review_batch(sample_pairs: list[tuple[str, str]]) -> list[int]` — returns indices of problematic translations.
  - Uses lightweight LLM to flag meaning loss, language mixing, obvious machine translation.
  - Configurable sampling rate (default 10% of translations).
- [ ] **`batcher.py`** — `TranslationAgent` class
  - **Input validation**: checks segments are non-empty, timestamps chronological, source language matches expected.
  - `build_batches(segments, batch_size=12, overlap=2) -> list[list[Segment]]`
    - Sliding window with 2-segment overlap for contextual continuity.
  - `translate_batch(batch, session, source_lang, target_lang) -> list[str]`
    - Calls `LLMSession.complete()`, parses JSON response.
    - **Mismatch fallback**: if `len(translated) != len(batch)`, retries line-by-line.
  - `translate_all(segments, session, quality_reviewer=None) -> list[TranslatedSegment]`
    - Processes all batches, optionally runs quality review on samples.
    - **Escalation logic**: if quality reviewer flags >30% of a batch, triggers re-transcription of affected chunks.
    - Deduplicates overlap segments after merging batches.

### Phase 5 — Serialization Module (`serialization/`)
- [ ] **`srt_writer.py`**
  - `to_timedelta(seconds: float) -> datetime.timedelta`
  - `build_subtitles(segments: list[TranslatedSegment]) -> list[srt.Subtitle]`
  - `write_srt(subtitles, output_path: Path, encoding="utf-8") -> Path`
    - Validates no duplicate indices or empty text blocks before writing.

### Phase 6 — Delivery Module (`delivery/`)
- [ ] **`muxer.py`**
  - `validate_srt(srt_path: Path) -> list[ValidationError]`
    - Checks sequence continuity, non-empty text, valid timestamp ordering.
  - `soft_mux(video_path, srt_path, output_path, language="eng") -> Path`
    - Calls `ffmpeg -i <video> -i <srt> -c copy -metadata:s:s:0 language=<lang> <output>`
  - `burn_subtitles(video_path, srt_path, output_path) -> Path`
    - Calls `ffmpeg -vf subtitles=<srt> ...` for hard-encoded delivery.

### Phase 7 — CLI & Pipeline Orchestrator
- [ ] **`pipeline.py`** — `run(config: Settings) -> Path`
  - Creates a UUID-named temp directory at the start of each run.
  - Calls each stage in order, threading typed data between them (`list[Chunk]` → `list[Segment]` → `list[TranslatedSegment]` → `Path`).
  - Logs progress per stage: name, item count, elapsed time.
  - On success: removes temp directory. On failure: preserves temp dir and logs its path.
  - Catches all stage-level exceptions; wraps and re-raises as `PipelineError`.
  - **Progress reporting**: uses `tqdm` for long-running operations, estimates remaining time.
  - **Resource monitoring**: tracks memory usage, warns if approaching limits.
- [ ] **`cli.py`** — Typer `app` with commands:
  - **`translate` command**:
    - Options: `--input PATH`, `--output PATH`, `--config PATH`, `--model PATH`, `--source-lang TEXT`, `--target-lang TEXT`, `--mux-mode [soft|burn|none]`.
    - Flags: `--verbose`, `--quiet`, `--dry-run`, `--force-overwrite`.
    - Progress bar with ETA and current stage indicator.
  - **`validate-config` command**: checks `config.toml` syntax and model file availability.
  - **`download-models` command**: downloads required models to `models/` directory.
  - Calls `load_config()` then merges any CLI overrides into the `Settings` object.
  - Calls `pipeline.run(config)` and prints a structured completion summary.
  - Registered as `[project.scripts] video-to-subtitles = "video_to_subtitles.cli:app"` in `pyproject.toml`.

### Phase 8 — Testing
All tests are tagged with `@pytest.mark.unit` or `@pytest.mark.integration`. CI runs unit tests only; integration tests run on demand.

**Unit tests** (`tests/unit/`) — all I/O mocked via `pytest-mock`:
- [ ] `test_audio.py` — FFmpeg command args, `AudioExtractionError` on non-zero exit.
- [ ] `test_chunker.py` — silence interval parsing, boundary selection, hard-cut fallback.
- [ ] `test_whisper.py` — `WhisperAgent` input validation, context prompt construction, repetition loop detection, recovery strategies, offset math.
- [ ] `test_prompts.py` — prompt structure, line count limits, character-per-line enforcement.
- [ ] `test_quality_reviewer.py` — quality flagging logic, sampling strategies, escalation thresholds.
- [ ] `test_batcher.py` — `TranslationAgent` input validation, sliding window size/overlap, deduplication after merge, escalation logic.
- [ ] `test_llm.py` — JSON parse success path, `JSONDecodeError` retry, 1:1 mismatch fallback.
- [ ] `test_srt_writer.py` — `timedelta` math precision, index continuity, empty-text guard.

**Integration tests** (`tests/integration/`) — require FFmpeg on `$PATH`:
- [ ] `test_pipeline.py` — runs `pipeline.run()` against `fixtures/sample.wav`, diffs output against `fixtures/expected.srt`.

---

## Configuration (`config.toml`)

```toml
[audio]
sample_rate = 16000
channels = 1

[chunking]
target_duration_seconds = 600   # ~10 minutes
silence_db = -35                # dB threshold for silence detection
silence_min_duration = 0.5      # Minimum silence length in seconds

[transcription]
model_size = "large-v3"         # faster-whisper model variant
language = "auto"               # Source language (or "auto" for detection)
device = "cpu"                  # "cpu" | "cuda"
compute_type = "int8"
min_duration_seconds = 5.0      # Minimum chunk duration to process
silence_threshold = 0.01        # RMS energy threshold for silence detection
word_count_threshold = 0.5      # Minimum words per second ratio

[translation]
model_path = "models/qwen2.5.gguf"
source_language = "auto"
target_language = "English"
batch_size = 12
batch_overlap = 2
n_ctx = 4096
temperature = 0.1
top_p = 0.9
max_chars_per_line = 37
max_lines_per_block = 2

[output]
encoding = "utf-8"
default_mux_mode = "soft"       # "soft" | "burn" | "none"

[quality_reviewer]
enabled = false                 # Optional quality check (adds latency)
sampling_rate = 0.1             # Sample 10% of translations
threshold = 0.3                 # Flag batch if >30% problematic
model_path = "models/quality_reviewer.gguf"  # Optional separate model

[recovery]
max_retries = 3                 # Maximum retry attempts per stage
backoff_factor = 2.0            # Exponential backoff multiplier
timeout_seconds = 300            # Per-operation timeout

[logging]
level = "INFO"                  # DEBUG | INFO | WARNING | ERROR
file_path = "logs/pipeline.log" # Rotating log file
max_file_size = "10 MB"         # Log rotation size
backup_count = 5                # Number of backup logs

[resources]
temp_dir = "temp"               # Temporary working directory
max_memory_gb = 8                # Memory usage limit
gpu_memory_fraction = 0.8        # GPU memory allocation fraction

[validation]
model_files_exist = true         # Check model files exist on startup
ffmpeg_available = true          # Check FFmpeg is installed
disk_space_min_gb = 5            # Minimum free disk space required
temp_dir_writable = true         # Check temp directory is writable
audio_codecs_supported = ["aac", "mp3", "wav"]  # Supported audio codecs
video_codecs_supported = ["h264", "h265", "vp9"]  # Supported video codecs
```

---

## Error Handling Strategy

| Failure Mode | Detection | Recovery |
|---|---|---|
| No silence found in window | `silencedetect` output empty for interval | Hard-cut at `target_duration`; let VAD handle edges |
| LLM line count mismatch | `len(translated) != len(batch)` | Retry batch one line at a time |
| Whisper empty segment | Segment text is blank or whitespace-only | Skip segment; log warning |
| Whisper repetition loop | n-gram frequency > 30% | Retry with beam_size=1, temperature=0.0 |
| FFmpeg non-zero exit | `subprocess.CalledProcessError` | Raise `PipelineError` with stderr captured |
| GGUF model not found | `FileNotFoundError` on load | Raise `ModelNotFoundError` with helpful message |
| Malformed JSON from LLM | `json.JSONDecodeError` | Retry with temperature=0; if still failing, fall back to line-by-line |
| Quality threshold exceeded | >30% of batch flagged by reviewer | Re-transcribe affected chunks with different parameters |
| Disk space insufficient | `OSError` during temp file creation | Clean existing temp files, raise `ResourceError` |
| GPU memory overflow | `CUDA out of memory` error | Fall back to CPU, reduce batch size |
| Operation timeout | Process exceeds `timeout_seconds` | Terminate, retry with smaller batch size |
| Language detection mismatch | `langdetect` ≠ expected language | Flag for review, continue with detected language |
| Extremely short video | Duration < 5 seconds | Skip chunking, process as single chunk |
| Multiple audio tracks | More than one audio stream detected | Use first track, log warning |
| No speech detected | All segments flagged as silent | Return empty SRT with warning |

### Recovery Escalation Rules

1. **Stage-level recovery** (max 3 attempts per stage):
   - Change parameters (beam_size, temperature, batch_size)
   - Switch GPU ↔ CPU
   - Reduce chunk/batch size

2. **Cross-stage escalation**:
   - Translation quality failure → Re-transcribe affected chunks
   - Transcription failure → Re-chunk with different silence threshold
   - Chunking failure → Process entire video as single chunk

3. **Terminal failures** (immediate stop):
   - Model files not found
   - FFmpeg not installed
   - Insufficient disk space after cleanup
   - All recovery attempts exhausted

---

## Key Constraints & Design Decisions

1. **Strict 1:1 line mapping** — Every input segment index must map to exactly one translated line. The pipeline must never silently drop or merge subtitles.
2. **Global timestamp authority** — All timing lives in `t_global` space. Local whisper timestamps are only intermediary values; they must be converted before leaving Stage 2.
3. **No network calls** — Whisper and Qwen 2.5 run fully locally. The pipeline must work offline after model download.
4. **Overlap deduplication** — Sliding-window batches share 2 segments at boundaries. The final merge step must deduplicate by segment index, always preferring the translation produced with more context (i.e., from a non-edge position in the batch).
5. **Temp file hygiene** — Chunk WAV files are written to a temp directory. On successful pipeline completion, temp files are removed. On failure, they are preserved for inspection.

---

## Edge Cases and Special Scenarios

### Video Input Edge Cases
| Scenario | Detection | Handling |
|---|---|---|
| Extremely short video (< 5s) | Duration check in preprocessing | Skip chunking, process as single chunk |
| Multiple audio tracks | `ffprobe` detects >1 audio stream | Use first track, log warning, offer `--audio-track` option |
| No audio track | `ffprobe` shows no audio streams | Raise `AudioExtractionError` with helpful message |
| Variable frame rate video | `ffprobe` shows variable fps | Preserve original timing, don't resample |
| Corrupt video with readable audio | FFmpeg extraction succeeds but video fails | Continue with audio-only processing |
| Video with no speech | All Whisper segments empty or silent | Return empty SRT file with warning |

### Resource Constraint Scenarios
| Scenario | Detection | Handling |
|---|---|---|
| Insufficient disk space | `OSError` during temp file creation | Clean existing temp files, reduce chunk size, or fail gracefully |
| GPU memory overflow | `CUDA out of memory` exception | Fall back to CPU, reduce batch size by 50% |
| System memory limit | `psutil` memory usage > 80% | Reduce concurrent operations, increase temp file cleanup |
| Model file too large for available RAM | File size check vs available memory | Use quantized model or fail with clear message |

### Quality Assurance Scenarios
| Scenario | Detection | Handling |
|---|---|---|
| Source language mismatch | `langdetect` ≠ expected language | Flag for review, continue with detected language |
| Mixed languages in source | Multiple languages detected in segments | Process with primary language, log mixed segments |
| Poor audio quality | Low RMS energy, high noise ratio | Increase VAD sensitivity, log quality warning |
| Rapid speaker changes | Many short segments with different patterns | Consider smaller chunk sizes for better context |

---

## Performance and Monitoring

### Performance Metrics
| Metric | Collection Method | Target |
|---|---|---|
| Processing speed | `time.perf_counter()` per stage | 1-2x real-time for CPU, 5-10x for GPU |
| Memory usage | `psutil.virtual_memory()` | < 8GB peak for 1-hour video |
| GPU utilization | `nvidia-ml-py` | > 80% when using GPU |
| Disk I/O | File size + processing time | < 100MB/min temp file creation |
| Translation quality | Sample review accuracy | > 95% acceptable translations |

### Progress Reporting
- **Stage-level progress**: "Transcribing chunk 3/15 (45%)"
- **Time estimates**: Based on current speed + remaining work
- **Resource indicators**: Memory bar, GPU usage indicator
- **Recovery notifications**: "Retrying chunk 7 with different parameters (attempt 2/3)"

### Logging Strategy
```python
# Structured logging with loguru
logger.info("stage_started", stage="transcription", chunks=15)
logger.debug("chunk_progress", chunk_id=7, progress=0.45, eta="00:12:34")
logger.warning("recovery_attempt", stage="translation", chunk_id=7, attempt=2, reason="quality_threshold")
logger.error("stage_failed", stage="transcription", error="RepetitionLoopError", chunk_id=7)
```

### Resource Management
- **Memory monitoring**: Warn at 70%, error at 90%
- **Temp file cleanup**: Automatic cleanup every 10 chunks
- **GPU memory management**: Clear cache between batches
- **Disk space check**: Pre-flight validation + runtime monitoring

---

## Security and Robustness

### Input Validation and Sanitization
- **File path validation**: Prevent directory traversal attacks
- **Video file verification**: Check file headers, not just extensions
- **Model file integrity**: SHA-256 checksums for downloaded models
- **Configuration validation**: Pydantic schema validation with clear error messages

### Sandboxing and Isolation
- **Subprocess execution**: FFmpeg runs with limited permissions
- **Temp directory isolation**: UUID-named directories with restricted permissions
- **Resource limits**: CPU and memory caps to prevent DoS
- **Network isolation**: No outbound connections after model download

### Error Information Disclosure
- **Sanitized error messages**: Don't expose system paths in user-facing errors
- **Log redaction**: Remove sensitive information from logs
- **Debug mode**: Optional verbose mode with full details for development
- **Error codes**: Standardized exit codes for automation

---

## Open Questions / Future Work

- [ ] Multi-GPU parallelism for transcription across chunks.
- [ ] Speaker diarization (pyannote.audio) for speaker-aware subtitle formatting.
- [ ] Web UI / progress dashboard (FastAPI + SSE or simple Streamlit).
- [ ] Support for `.vtt` output format in addition to `.srt`.
- [ ] Confidence-score filtering: skip Whisper segments below a threshold.
- [ ] Resume/checkpoint support for very long videos (save per-chunk state to disk).
- [ ] Batch processing mode: process multiple videos in sequence.
- [ ] Custom subtitle styling (font, color, position) for burn-in mode.
- [ ] Audio normalization preprocessing for better transcription quality.
- [ ] Integration with subtitle editing tools for manual correction workflow.

---

## Deployment and Distribution

### Packaging Strategy
- **PyPI package**: `pip install video-to-subtitles`
- **Docker image**: Multi-stage build with FFmpeg and models pre-installed
- **Standalone binary**: PyInstaller for Windows/macOS/Linux without Python dependency
- **Model distribution**: Separate download via CLI or automatic first-run download

### Installation Methods
```bash
# Standard pip install
pip install video-to-subtitles

# With GPU support
pip install video-to-subtitles[gpu]

# Docker with all dependencies
docker run -v $(pwd):/workspace video-to-subtitles translate input.mp4

# Standalone binary (no Python required)
./video-to-subtitles translate input.mp4
```

### System Requirements
| Platform | Minimum | Recommended |
|---|---|---|
| CPU | 4 cores, 8GB RAM | 8 cores, 16GB RAM |
| GPU | None (CPU mode) | NVIDIA GPU with 8GB VRAM |
| Storage | 10GB free | 50GB free (for models) |
| OS | Windows 10, macOS 10.15, Ubuntu 20.04 | Latest versions |

### CI/CD Pipeline
- **GitHub Actions**: Run unit tests on every PR
- **Integration tests**: Weekly on multiple OS/GPU combinations
- **Performance benchmarks**: Track processing speed over time
- **Model updates**: Automated testing when new model versions released
- **Release process**: Semantic versioning with changelog

### Documentation Structure
- **User guide**: Installation, basic usage, configuration
- **API reference**: Auto-generated from docstrings
- **Troubleshooting guide**: Common errors and solutions
- **Performance tuning**: GPU vs CPU, batch size optimization
- **Model management**: Download, update, custom models

### Model Sources and URLs
- **Whisper models**: Downloaded automatically by `faster-whisper` from HuggingFace
- **Qwen 2.5 GGUF**: Primary source - HuggingFace model repository
  - Recommended: `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (4.37GB, good balance)
  - Alternative: `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` (1.0GB, faster)
- **Quality reviewer (optional)**: Smaller model like `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`
- **SHA-256 checksums**: Provided in `models/checksums.txt` for verification

### Exit Codes
| Code | Meaning | When used |
|---|---|---|
| 0 | Success | Pipeline completed successfully |
| 1 | General error | Unhandled exception, invalid arguments |
| 2 | Model error | Models not found, failed to load |
| 3 | Audio error | FFmpeg not installed, audio extraction failed |
| 4 | Resource error | Insufficient disk space, memory limits exceeded |
| 5 | Configuration error | Invalid config.toml, missing required settings |
| 6 | Validation error | Input file validation failed |
| 130 | User interrupt | Ctrl+C / SIGINT received |

### State Persistence and Recovery
- **Checkpoint directory**: `.coda/checkpoints/` for long-running operations
- **Per-chunk state**: Save transcription results after each successful chunk
- **Resume capability**: `--resume` flag to continue from last checkpoint
- **State format**: JSON with chunk_id, stage, timestamp, and data hash
- **Cleanup policy**: Automatic cleanup after 7 days, configurable
