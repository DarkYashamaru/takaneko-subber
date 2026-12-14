# MVP: Quality-First Japanese Idol Subtitle Pipeline

## Summary

This project produces English SRT subtitles from Japanese idol streams,
interviews, and variety content using a fully local pipeline after model setup:

```text
media -> 16 kHz WAV chunks -> continuous Kotoba ASR -> speaker assignment -> Japanese review -> Qwen translation -> SRT
```

Kotoba-Whisper v2.2 is the only production ASR. The same local Japanese-tuned
pyannote stack supplies speaker metadata after continuous transcription rather
than cutting the audio into speaker turns before ASR. This composition restores
coherent Japanese and avoids hallucinations from extremely short diarized clips.
Kotoba v2.1 and the turn-sliced v2.2 backend remain diagnostic code only.

References:

- [Kotoba-Whisper v2.2](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.2)
- [Japanese CallHome diarization model](https://huggingface.co/diarizers-community/speaker-segmentation-fine-tuned-callhome-jpn)
- [pyannote speaker diarization 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)

## Stage Contracts

```python
Preprocessor.run(path) -> list[Chunk]
JapaneseTranscriber.transcribe(chunks, context) -> list[Segment]
JapaneseTranscriber.transcribe_detailed(chunks, context) -> TranscriptionResult
LocalTranslator.translate(segments) -> list[TranslatedSegment]
SubtitleWriter.write(segments, output_path) -> Path
```

- `TranscriptionResult.raw_segments` contains unpunctuated Kotoba output.
- `TranscriptionResult.segments` is the exact processed Japanese sent to Qwen.
- `TranscriptionResult.rejected_segments` preserves filtered text and reasons.
- Global timestamps remain chronological and positive; speaker IDs are optional.
- Translation preserves timestamps, Japanese source, order, speaker metadata,
  and exact segment count.

## Pipeline

### Preprocess

FFmpeg extracts 16 kHz mono PCM WAV. Long inputs are divided into contiguous
chunks targeting 600 seconds. A silence midpoint within 60 seconds of the target
is preferred; otherwise the pipeline hard-cuts at the target. Chunk offsets are
added after ASR so every timestamp refers to the original media.

### Transcribe Japanese

The local `models/asr/kotoba-whisper-v2.2` weights run through the standard
Transformers ASR pipeline with CUDA float16, SDPA, Japanese transcription,
attention masks, and configurable decoding controls loaded from `config.toml`.
The conservative default uses 15-second windows, a 2.5-second stride, greedy
decoding, and no previous-token context. Sequential long-form decoding,
temperature fallback, beam search, confidence thresholds, and bounded context
prompting are available for manual quality experiments. CUDA OOM retries use
the configured descending batch sizes; CPU offload and automatic model fallback
are prohibited.

The local pyannote 3.1 pipeline uses its explicit segmentation and embedding
checkpoints plus the Japanese CallHome segmentation model. Automatic speaker
counting is the default; `--speakers N` forwards a known count.

Diarization runs independently over the same audio. Each continuous ASR segment
is assigned to the speaker with the greatest accumulated timestamp overlap.
Ties use lexical speaker-ID order. Boundaries are trimmed to the enclosing
detected speech overlap. Segments without a diarization match are retained with
no speaker ID.

Raw Japanese is captured before cleanup. Processed Japanese applies the local
`pcs_47lang` punctuator, same-speaker deduplication, subtitle splitting, and a
plausibility filter. Text of at least three normalized characters is rejected
when it exceeds 15 characters per second; every rejection remains in the raw
SRT and rejection JSON. Each run also records its effective transcription
configuration in the review directory.

### Translate To English

Qwen2.5-7B-Instruct Q4_K_M runs through managed `llama-server` with all layers
on the RTX 3060 Ti, a 4096-token context, and strict JSON output. ASR and
diarization leave VRAM before Qwen starts.

The Japanese prompt contains no `SPEAKER_XX` labels. Only glossary terms present
in the current batch are supplied. Qwen is instructed to translate ambiguous
text conservatively and not infer names or facts. Output containing malformed
JSON, changed counts, numbering, notes, speaker labels, or missing required
terminology is rejected and retried.

### Serialize And Validate

For requested English output `episode.srt`, each run writes:

- `episode_jp_raw.srt`: unpunctuated Kotoba output;
- `episode_jp.srt`: exact processed Japanese sent to Qwen;
- `episode.srt`: English translation;
- `.work/<input>/japanese-raw-segments.json`;
- `.work/<input>/japanese-rejected-segments.json`;
- `.work/<input>/japanese-segments.json`;
- `.work/<input>/review-segments.json`.

The writer verifies UTF-8 encoding, continuous indices, non-empty bodies,
millisecond timestamps, positive durations, chronological starts, and unchanged
counts. It can serialize overlaps, though quality-first continuous ASR does not
duplicate one utterance for every simultaneous speaker.

## Setup And Usage

Target environment: Windows x64, Python 3.11, RTX 3060 Ti 8 GB, and CUDA
12.4-compatible drivers. Accept the gated pyannote agreements, then run:

```powershell
.\scripts\setup.ps1
.\.venv\Scripts\hf.exe auth login
.\scripts\download-models.ps1
.\.venv\Scripts\takaneko-subber.exe translate --input input.mp4 --speakers auto
```

When `--output` is omitted, the final extension is replaced with `.srt` beside
the input. An explicit `--output` overrides that default. The CLI emits
timestamped preprocessing, transcription, diarization, translation-batch, and
serialization progress to stderr during long runs.

Use `--speakers 4` for the reviewed four-idol fixture. Runtime sets Hugging Face
and Transformers offline modes and fails clearly when assets are missing.

## Tests And Acceptance

The deterministic suite covers preprocessing, local assets, continuous ASR
options, OOM fallback, global offsets, speaker assignment and ties, missing
speaker matches, raw/processed/rejected stage separation, punctuation, splitting,
translation validation, sidecar naming, UTF-8 SRT, and mocked end-to-end output.

The CUDA smoke test loads continuous Kotoba v2.2 and Japanese diarization on the
RTX 3060 Ti. The reviewed three-minute fixture must have no fabricated `ごめん`
in the silent opening, no multi-character 50-100 ms processed cues, no English
speaker labels, and no mismatch between processed Japanese and Qwen source.
Human review of both Japanese SRTs remains mandatory before the full video.

YouTube ASR is only a manual recall reference. Output below 60% of its Japanese
character count is a warning to investigate, not an automatic score.

## Limitations

Diarization does not separate voices from a mono mix. Quality-first continuous
ASR prioritizes coherent Japanese and may capture only the dominant utterance
during dense crosstalk. Speaker IDs are anonymous, punctuation remains imperfect
for casual speech, and translation requires human review. Source separation,
alternate production ASR, muxing, burn-in, web UI, agents, automatic downloads,
and comparison subsystems remain outside the MVP.
