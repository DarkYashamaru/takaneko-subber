# takaneko-subber

Local Japanese-to-English subtitle generation for Takane no Nadeshiko streams,
interviews, and variety content.

The project is an MVP aimed at producing reviewable UTF-8 SRT subtitles from
Japanese media on a Windows workstation with an NVIDIA GPU. It uses
Kotoba-Whisper v2.2 for Japanese speech recognition and speaker diarization,
then translates each detected utterance with a local Qwen2.5 model through
`llama.cpp`.

After the one-time dependency and model setup, normal pipeline runs are fully
local and offline.

## Current Status

The implemented pipeline covers:

- video or audio input through FFmpeg;
- silence-aware 16 kHz mono WAV chunking;
- Japanese ASR with Kotoba-Whisper v2.2;
- Japanese-tuned pyannote speaker diarization;
- quality-first continuous transcription with speaker metadata;
- local punctuation restoration;
- Japanese-to-English translation with strict 1:1 JSON batches;
- Japanese review SRT, English SRT, and JSON review artifacts;
- contract, integration, and opt-in hardware tests.

The target machine is Windows x64 with Python 3.11, an RTX 3060 Ti with 8 GB
VRAM, and CUDA 12.4-compatible NVIDIA drivers. Other CUDA GPUs may work, but
they are not the current acceptance target.

See [MVP.md](MVP.md) for the implementation contracts and acceptance criteria.
[PLAN.md](PLAN.md) contains the broader project direction and deferred ideas.

## Pipeline

```text
media input
    |
    v
FFmpeg: 16 kHz mono PCM WAV and silence-aware chunks
    |
    v
Kotoba-Whisper v2.2: continuous Japanese ASR
    |
    +--> raw Japanese SRT
    |
Japanese pyannote diarization, punctuation, validation, and splitting
    |
    +--> processed Japanese SRT and stage JSON
    |
    v
Qwen2.5-7B-Instruct Q4_K_M through llama-server
    |
    v
validated English UTF-8 SRT and bilingual review JSON
```

The production ASR path is Kotoba-Whisper v2.2 only. Missing v2.2 or
diarization assets cause a clear failure; runtime does not download models,
offload ASR to the CPU, or silently fall back to Kotoba v2.1.

### Preprocessing

FFmpeg extracts mono 16-bit PCM at 16 kHz. Recordings are divided into chunks
targeting 600 seconds. The splitter prefers the midpoint of a nearby silence
within a 60-second search window and uses a hard cut when no silence is found.
Every chunk records its global offset so later timestamps refer to the original
media timeline.

### Japanese ASR And Diarization

Kotoba-Whisper v2.2 runs with:

- CUDA and `torch.float16`;
- SDPA attention;
- Japanese transcription (`language=ja`);
- configurable chunked or sequential decoding, defaulting to 15-second windows
  with a 2.5-second stride;
- batch fallback from 4 to 2 to 1 after CUDA out-of-memory errors;
- deterministic greedy decoding, previous-token conditioning off, context
  prompting off, and stable-ts disabled by default.

The diarization stack combines pyannote speaker diarization 3.1 with Kotoba's
documented Japanese CallHome segmentation model. Speaker counting is automatic
unless a known count is supplied with `--speakers N`.

Production transcribes each external chunk continuously before diarization.
Each ASR segment is assigned to the speaker with the greatest timestamp overlap,
and its boundaries are trimmed to the enclosing detected speech. A deterministic
speaker-ID tie break is used; speech without a diarization match remains in the
transcript without a speaker ID. This avoids hallucinations caused by sending
very short speaker turns to Whisper.

The old turn-sliced v2.2 implementation remains diagnostic code only. Continuous
ASR favors coherent Japanese over separately recovering every voice in dense
simultaneous speech.

The local `pcs_47lang` punctuation model is applied after recognition. Invalid
punctuation output falls back to the original Japanese text. Processed Japanese
also rejects text of at least three characters when its timing would exceed 15
characters per second. Rejected text remains visible in the raw SRT and rejection
JSON rather than disappearing silently.

### Translation

The ASR and diarization models are released from VRAM before translation.
`llama-server` then loads Qwen2.5-7B-Instruct Q4_K_M with all layers on the GPU,
a 4096-token context, quantized KV cache, Flash Attention, and one parallel
slot.

Translations are requested in batches of 12 using a strict JSON-array schema.
The translator rejects malformed output, changed counts, ordinal prefixes,
notes, and `SPEAKER_XX` labels, then retries within the configured limit.
Numeric or punctuation-only cues such as `18.` are preserved directly and
reinserted into their original batch positions instead of being mistaken for
model-added numbering.
Timestamps, Japanese source text, order, and speaker IDs must remain unchanged.

[takaneko_stt_context.yaml](takaneko_stt_context.yaml) supplies canonical group
and member names, readings, nicknames, idol terminology, and song titles. Only
terms present in the current batch are included in the translation prompt so
the glossary cannot prime unrelated names. The context is not passed to Kotoba
as an ASR prompt because prompting reduced recall on the reviewed fixture.

### Subtitle Output

The writer validates continuous indices, non-empty bodies, millisecond
timestamps, chronological starts, positive durations, UTF-8 encoding, and an
unchanged segment count.

The writer supports overlapping cues and prefixes cross-speaker overlaps with
`- `. The quality-first backend does not duplicate one continuous ASR segment
for every active speaker, so heavily simultaneous voices may remain represented
by only the dominant decoded utterance.

## Requirements

Install or provide the following before setup:

- Windows 10 or 11 x64;
- Python 3.11 available through `py -3.11`;
- Git, required for the pinned `diarizers` dependency;
- FFmpeg and FFprobe available on `PATH`;
- an NVIDIA driver compatible with the CUDA 12.4 PyTorch build;
- the Windows x64 CUDA 12.4 build of `llama.cpp`;
- enough disk space for the Python environment, ASR stack, diarization models,
  punctuation model, translation GGUF, and generated WAV files.

The repository expects `llama-server.exe` at:

```text
llama-b10686-bin-win-cuda-12.4-x64/llama-server.exe
```

The CUDA runtime DLL archive distributed with that `llama.cpp` release may also
be needed if the executable cannot find its CUDA DLLs. Keep those DLLs beside
the `llama.cpp` executables as documented by the release.

Confirm the external tools are visible:

```powershell
py -3.11 --version
git --version
ffmpeg -version
ffprobe -version
nvidia-smi
```

## Installation

Run all commands from the repository root in PowerShell.

### 1. Create The Python Environment

```powershell
.\scripts\setup.ps1
```

The script creates `.venv`, installs the CUDA 12.4 builds of PyTorch 2.5.1 and
Torchaudio 2.5.1, and installs the project with its pinned ASR and development
dependencies.

Activation is optional when using the explicit executable paths shown below.
To activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Authorize The Gated Models

Accept the model agreements while signed into the Hugging Face account whose
token will be used:

- [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
- [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)

Authenticate the project environment:

```powershell
.\.venv\Scripts\hf.exe auth login
```

The token is needed only to download gated assets. Do not commit it or add it to
`config.toml`.

### 3. Download The ASR Stack

```powershell
.\scripts\download-models.ps1
```

The downloader takes explicit snapshots into `models/`; normal application
runs use local paths and set Hugging Face and Transformers to offline mode.

### 4. Add The Translation Model

Place the default translator at:

```text
models/qwen2.5-7b-instruct-q4_k_m.gguf
```

The optional comparison model belongs at:

```text
models/C3TR-Adapter-Q3_k_m.gguf
```

Qwen is the production default because it follows the strict JSON contract
reliably. The C3TR model is retained for manual experiments and is not selected
automatically.

## Expected Model Layout

Large model files are intentionally excluded from Git.

```text
models/
|-- asr/
|   `-- kotoba-whisper-v2.2/
|-- diarization/
|   |-- speaker-diarization-3.1/
|   |-- segmentation-3.0/
|   |-- wespeaker-voxceleb-resnet34-LM/
|   `-- callhome-jpn/
|-- punctuation/
|   `-- pcs_47lang/
|-- qwen2.5-7b-instruct-q4_k_m.gguf
`-- C3TR-Adapter-Q3_k_m.gguf
```

## Usage

Generate subtitles beside the input with automatic speaker-count detection:

```powershell
.\.venv\Scripts\takaneko-subber.exe translate `
  --input "D:\Media\input.mp4" `
  --speakers auto
```

This writes `D:\Media\input.srt`, `D:\Media\input_jp.srt`, and
`D:\Media\input_jp_raw.srt`. The default replaces only the input's final
extension, so `episode.part-1.mkv` becomes `episode.part-1.srt`.

When the number of speakers is known, provide it explicitly. The reviewed
TAKANEKO TV fixture contains four idols:

```powershell
.\.venv\Scripts\takaneko-subber.exe translate `
  --input "D:\Media\takaneko-test.mp4" `
  --speakers 4
```

Supply `--output` only when a different directory or filename is desired:

```powershell
.\.venv\Scripts\takaneko-subber.exe translate `
  --input "D:\Media\input.mp4" `
  --output "D:\Subtitles\episode-57.en.srt" `
  --speakers 4
```

Use an alternate configuration file with `--config`:

```powershell
.\.venv\Scripts\takaneko-subber.exe translate `
  --input "D:\Media\input.mp4" `
  --output "D:\Media\input.en.srt" `
  --config ".\config.toml"
```

`--speakers` accepts `auto` or a positive integer. Supplying the known count can
improve diarization consistency, while `auto` is useful for recordings with an
unknown or changing cast.

Long runs print timestamped progress to the terminal. Representative output is:

```text
[00:00:00] Input: D:\Media\input.mp4
[00:00:02] Extracting 16 kHz mono audio with FFmpeg.
[00:00:15] Loading Kotoba ASR, Japanese diarization, and punctuation models.
[00:00:22] Transcribing audio chunk 1/2 (600.0s).
[00:01:31] Kotoba decoding complete. Running speaker diarization.
[00:02:04] Japanese processing complete: 312 raw, 3 rejected, 326 processed segment(s).
[00:02:08] Qwen is ready. Starting Japanese-to-English translation.
[00:02:08] Translating batch 1/28 (segments 1-12).
[00:03:12] English subtitles written to D:\Media\input.srt.
```

Progress lines go to stderr and the final success summary remains on stdout.
Dependency warnings may appear between progress lines without affecting them.

## Generated Files

For English output `episode.srt`, two Japanese sidecars are written beside it:

```text
episode.srt          # English translation
episode_jp.srt       # exact processed Japanese sent to Qwen
episode_jp_raw.srt   # Kotoba text before punctuation and filtering
```

Intermediate and review files are written below `.work/episode/`:

```text
.work/episode/
|-- audio-16k-mono.wav
|-- chunks/
|   |-- chunk-0001.wav
|   `-- ...
|-- japanese-raw-segments.json
|-- japanese-rejected-segments.json
|-- japanese-segments.json
|-- transcription-settings.json
`-- review-segments.json
```

- `japanese-raw-segments.json` records unpunctuated Kotoba output.
- `japanese-rejected-segments.json` records filtered text and its reason.
- `japanese-segments.json` is the exact processed input supplied to Qwen.
- `transcription-settings.json` records the effective ASR settings, local model
  path, configuration path, and requested speaker count for the latest run.
- `review-segments.json` contains timestamps, source and translated text, and
  speaker IDs.
- `.work/llama-server.log` captures translator server startup and runtime logs.
- `.work/huggingface-v2.2/` contains a generated local-only diarization pipeline
  configuration, not downloaded model weights.

`.work/` can consume substantial disk space because it retains extracted WAV
audio and chunks. Remove completed job directories manually when their review
artifacts are no longer needed.

## Configuration

The default settings live in [config.toml](config.toml).
When the command is run from the repository root, this file is loaded
automatically; the normal `translate` command does not need `--config`.

Important groups are:

| Section | Purpose |
| --- | --- |
| `paths` | FFmpeg, llama.cpp, model, context, and work-directory paths |
| `audio` | Required 16 kHz mono extraction format |
| `chunking` | External recording chunk length and silence detection |
| `transcription` | Kotoba CUDA, diarization, batching, filtering, and splitting |
| `translation` | GGUF model, llama-server, JSON batches, and subtitle wrapping |
| `output` | SRT text encoding |

Paths are resolved relative to the configuration file. Keep alternate files in
the repository root, such as `config.sequential.toml`, so the existing relative
model paths continue to resolve. Select one with `--config` when needed.

The principal ASR quality controls are:

| Setting | Meaning |
| --- | --- |
| `decoding_mode` | `chunked` for faster independent windows or `sequential` for long-form context |
| `chunk_length_seconds` | Internal window size used only by chunked mode |
| `stride_length_seconds` | Repeated audio on each side of a chunk boundary |
| `condition_on_prev_tokens` | Carries decoded context in sequential mode |
| `num_beams` | `1` for greedy decoding; larger values explore more candidates |
| `temperatures` | One chunked temperature or ordered sequential fallback attempts |
| `compression_ratio_threshold` | Sequential mode: rejects suspiciously repetitive attempts |
| `logprob_threshold` | Sequential mode: rejects low-confidence attempts |
| `no_speech_threshold` | Sequential mode: suppresses likely non-speech windows |
| `prompt_enabled` | Builds a bounded names-and-terms prompt from the context YAML |

A conservative starting profile is:

```toml
[transcription]
decoding_mode = "chunked"
chunk_length_seconds = 15
stride_length_seconds = 2.5
condition_on_prev_tokens = false
num_beams = 1
temperatures = [0.0]
compression_ratio_threshold = 1.35
logprob_threshold = -1.0
no_speech_threshold = 0.6
prompt_enabled = false
```

A sequential candidate can start with:

```toml
decoding_mode = "sequential"
condition_on_prev_tokens = true
num_beams = 1
temperatures = [0.0, 0.2, 0.4, 0.6]
```

Chunked mode cannot use previous-token conditioning because its windows are
decoded independently. It also requires exactly one temperature because the
installed Transformers version supports temperature fallback and confidence
thresholds only during sequential long-form generation. Beam counts above one
require `temperatures = [0.0]`; beam search and temperature sampling are
intentionally not combined. Invalid values fail before model loading with a
focused configuration error.

Japanese, CUDA float16, offline local model loading, timestamp output,
diarization, and stable-ts being disabled remain fixed MVP constraints. Batch
sizes affect memory and speed rather than recognition quality.

The translator uses port `8123` on `127.0.0.1`. Change `translation.port` if
another local process already occupies it.

## Testing

Run the deterministic suite:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

These tests mock heavyweight inference and cover stage contracts,
preprocessing, offline asset validation, continuous ASR options, speaker
assignment, stage artifacts, hallucination filtering, punctuation fallback,
translation schema validation, SRT serialization, and the end-to-end pipeline.

Run the 30-second Kotoba CUDA smoke test against the first root-level MP4:

```powershell
$env:RUN_HARDWARE_SMOKE = "1"
.\.venv\Scripts\python.exe -m pytest tests\test_hardware.py -v
Remove-Item Env:RUN_HARDWARE_SMOKE
```

The hardware test currently asserts the exact target GPU name (`NVIDIA GeForce
RTX 3060 Ti`) and requests four speakers.

Run the local Qwen/llama-server smoke test:

```powershell
$env:RUN_TRANSLATION_SMOKE = "1"
.\.venv\Scripts\python.exe -m pytest tests\test_translation_hardware.py -v
Remove-Item Env:RUN_TRANSLATION_SMOKE
```

Check the installed dependency graph separately:

```powershell
.\.venv\Scripts\python.exe -m pip check
```

## Recommended Acceptance Workflow

Create a first-three-minute fixture without re-encoding:

```powershell
ffmpeg -hide_banner -y -i "D:\Media\episode.mp4" -t 180 -map 0 -c copy "D:\Media\episode-first-3m.mp4"
```

1. Extract or use a speech-heavy three-minute fixture.
2. Run it with the known speaker count, such as `--speakers 4`.
3. Review `<output>_jp_raw.srt` to judge Kotoba before cleanup.
4. Review `<output>_jp.srt` to see the exact Japanese sent to Qwen.
5. Inspect `japanese-rejected-segments.json` for filtered speech.
6. Review the English SRT for translation-only errors, names, and natural tone.
7. Inspect interruptions and simultaneous speech with the quality-first tradeoff
   in mind.
8. Process the complete recording only after the short fixture is acceptable.

YouTube Japanese ASR may be used as a loose manual recall reference. A result
with fewer than 60% of YouTube's Japanese character count is a warning to
investigate missing speech, not an automatic accuracy score. The repository
does not implement YouTube subtitle comparison or automatic scoring.

## Troubleshooting

### A model is reported missing

Confirm every directory in the expected model layout exists and contains its
snapshot. Rerun `scripts/download-models.ps1` for the ASR, punctuation, and
diarization assets. The application will not fetch missing files at runtime.

### Hugging Face returns 401 or 403

Accept both pyannote agreements with the same account used by the local token,
then run `.\.venv\Scripts\hf.exe auth login` again. Authorization approval and
authentication are separate steps.

### FFmpeg or FFprobe is not found

Add their directory to `PATH`, or replace the `paths.ffmpeg` and
`paths.ffprobe` entries in `config.toml` with absolute executable paths.

### CUDA runs out of memory during ASR

The transcriber automatically retries batches at 4, 2, and 1. If batch size 1
also fails, close other GPU applications and retry. ASR CPU offload is
deliberately disabled.

### Whisper reports no ending timestamp

Whisper can omit the final timestamp when a decoding window ends in the middle
of a word. The pipeline recovers that segment end from the next ASR cue, the
enclosing diarization turn, or the audio-chunk duration, and reports the recovery
in CLI progress. The `torch.load`, deprecated `inputs`, TF32, and pyannote
pooling messages printed by the pinned dependencies are warnings rather than
pipeline failures.

### llama-server exits during startup

Inspect `.work/llama-server.log`. Common causes are a missing GGUF, an incorrect
`llama_server` path, missing CUDA runtime DLLs, port `8123` already being used,
or insufficient free VRAM.

### Overlapping speech is still incomplete

Diarization identifies periods where speakers are active; it does not separate
voices from a mono mix. Continuous Kotoba ASR generally captures the dominant
utterance, then diarization assigns one primary speaker. Dense crosstalk can
therefore remain incomplete even when speaker activity is detected correctly.

## Repository Layout

```text
src/takaneko_subber/
|-- cli.py           # Typer command-line interface
|-- contracts.py     # Chunk and subtitle segment contracts
|-- idol_context.py  # YAML context loading
|-- llama_server.py  # Managed local llama.cpp server
|-- pipeline.py      # Production and test orchestration
|-- preprocess.py    # FFmpeg extraction and silence-aware chunking
|-- settings.py      # TOML loading and production validation
|-- subtitle.py      # UTF-8 SRT writing and validation
|-- transcribe.py    # Kotoba v2.2, diarization, punctuation, splitting
`-- translate.py     # Strict local translation batches

scripts/             # Environment and model setup
tests/               # Unit, integration, and opt-in hardware tests
models/              # Ignored local model weights
.work/               # Ignored generated audio, review files, and logs
```

## Known Limitations And Deferred Work

- Speaker diarization does not perform source separation.
- Speaker IDs are anonymous labels, not member-name identification.
- Continuous ASR prioritizes coherent dialogue and may not produce a distinct
  subtitle for every simultaneous speaker.
- Punctuation was trained primarily on news-like text and can be imperfect for
  casual idol conversation.
- Translation quality still requires human review, especially for jokes,
  wordplay, names, and rapidly overlapping dialogue.
- Only SRT generation is in scope; muxing, burn-in, and player delivery are not
  implemented.
- There is no web UI, batch mode, checkpoint resume, automatic model download,
  comparison dashboard, generic speech separator, alternate production ASR, or
  autonomous agent/reviewer loop.
- Kotoba v2.1 and turn-sliced v2.2 code are retained for diagnostics only and
  are not production fallbacks.

## Primary Model References

- [Kotoba-Whisper v2.2](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.2)
- [Japanese CallHome speaker segmentation](https://huggingface.co/diarizers-community/speaker-segmentation-fine-tuned-callhome-jpn)
- [pyannote speaker diarization 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
- [pyannote segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0)
- [pcs_47lang punctuation](https://huggingface.co/anchor-flux/punct-pcs-47lang)
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

## License

No license file has been added yet. Until one is selected, the repository is not
offered under an open-source license.
