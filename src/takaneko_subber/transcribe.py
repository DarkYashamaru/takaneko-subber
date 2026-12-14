from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import shutil
from difflib import SequenceMatcher
from typing import Any, Protocol, Sequence
import unicodedata

import yaml

from .contracts import Chunk, RejectedSegment, Segment, TranscriptionResult
from .idol_context import IdolContext
from .progress import ProgressCallback, no_progress
from .settings import TranscriptionSettings


class ASRBackend(Protocol):
    def transcribe(
        self, path: Path, prompt: str, batch_size: int
    ) -> dict[str, Any]: ...


class PunctuationBackend(Protocol):
    def punctuate(self, texts: Sequence[str]) -> list[str]: ...


@dataclass(frozen=True, slots=True)
class SpeakerTurn:
    start: float
    end: float
    speaker_id: str

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError("speaker turn timestamps are invalid")
        if not self.speaker_id.strip():
            raise ValueError("speaker turn must have an identifier")


def build_asr_prompt(context: IdolContext, max_chars: int = 240) -> str:
    raw = context.raw
    group = raw["group"]
    parts = [
        group["canonical_name"],
        *(member["canonical"] for member in raw.get("members", [])),
        *group.get("aliases", []),
    ]
    for member in raw.get("members", []):
        parts.extend(member.get("known_aliases", []))
    parts.extend(member["canonical"] for member in raw.get("former_members", []))
    parts.extend(item["canonical"] for item in raw.get("group_vocabulary", []))
    parts.extend(raw.get("song_and_release_vocabulary", []))

    prompt = "、".join(parts)
    return prompt[:max_chars].rstrip("、")


class LocalJapanesePunctuator:
    _JA_PUNCTUATION = ("!", "?", "！", "？", "、", "。")

    def __init__(self, model_path: Path) -> None:
        if not model_path.is_dir() or not any(model_path.iterdir()):
            raise FileNotFoundError(f"punctuation model is missing: {model_path}")
        from punctuators.models import PunctCapSegModelONNX
        from punctuators.models.punc_cap_seg_model import PunctCapSegConfigONNX

        config = PunctCapSegConfigONNX(
            directory=str(model_path),
            spe_filename="spe_unigram_64k_lowercase_47lang.model",
            model_filename="punct_cap_seg_47lang_int8.onnx",
            config_filename="config.yaml",
        )
        self._model = PunctCapSegModelONNX(config)

    def punctuate(self, texts: Sequence[str]) -> list[str]:
        try:
            inferred = self._model.infer(list(texts))
        except Exception:
            return list(texts)
        output: list[str] = []
        for raw, pieces in zip(texts, inferred):
            punctuated = "".join(pieces).strip()
            output.append(self.validate(raw, punctuated))
        if len(output) != len(texts):
            return list(texts)
        return output

    @classmethod
    def validate(cls, raw: str, punctuated: str) -> str:
        if (
            not punctuated
            or "unk" in punctuated.lower()
            or any(mark in raw for mark in cls._JA_PUNCTUATION)
        ):
            return raw
        if punctuated.count("。") > 1:
            punctuated = punctuated.replace("。", "") + "。"
        return punctuated


class KotobaTransformersBackend:
    """Diagnostic single-stream backend for the previously tested v2.1 model."""

    def __init__(
        self,
        model_path: Path,
        settings: TranscriptionSettings,
        cache_dir: Path | None = None,
    ) -> None:
        if not model_path.is_dir() or not any(model_path.iterdir()):
            raise FileNotFoundError(f"ASR model is missing: {model_path}")

        cache_dir = cache_dir or model_path / ".runtime-cache"
        modules_cache = cache_dir / "modules"
        modules_cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache_dir)
        os.environ["HF_MODULES_CACHE"] = str(modules_cache)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        import torch
        import transformers.dynamic_module_utils as dynamic_modules
        from transformers import AutoProcessor, pipeline

        dynamic_modules.HF_MODULES_CACHE = str(modules_cache)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Kotoba-Whisper in this MVP")

        self._torch = torch
        self._settings = settings
        self._device = settings.device + ":0"
        self._processor = AutoProcessor.from_pretrained(
            str(model_path),
            cache_dir=str(cache_dir),
            local_files_only=True,
            trust_remote_code=True,
        )
        self._pipeline = pipeline(
            model=str(model_path),
            torch_dtype=torch.float16,
            device=self._device,
            model_kwargs={"attn_implementation": settings.attention},
            trust_remote_code=True,
            punctuator=False,
            stable_ts=settings.stable_ts,
        )
        self._pipeline.feature_extractor.return_attention_mask = True
        self._pipeline.model.generation_config.forced_decoder_ids = None
        official_postprocess = self._pipeline.postprocess

        def postprocess(model_outputs: list[dict[str, Any]], **kwargs: Any) -> Any:
            self._ensure_batched_audio(model_outputs)
            return official_postprocess(model_outputs, **kwargs)

        self._pipeline.postprocess = postprocess

    def transcribe(
        self, path: Path, prompt: str, batch_size: int
    ) -> dict[str, Any]:
        generate_kwargs = {
            "language": self._settings.language,
            "task": "transcribe",
            "condition_on_prev_tokens": self._settings.condition_on_prev_tokens,
        }
        if prompt.strip():
            generate_kwargs["prompt_ids"] = self._fit_prompt_ids(prompt).to(
                self._device
            )
        return self._pipeline(
            str(path),
            chunk_length_s=self._settings.chunk_length_seconds,
            stride_length_s=self._settings.stride_length_seconds,
            batch_size=batch_size,
            return_timestamps=True,
            generate_kwargs=generate_kwargs,
        )

    def clear_cuda_cache(self) -> None:
        self._torch.cuda.empty_cache()

    def _fit_prompt_ids(self, prompt: str) -> Any:
        terms = prompt.split("、")
        for length in range(len(terms), 0, -1):
            prompt_ids = self._processor.get_prompt_ids(
                "、".join(terms[:length]), return_tensors="pt"
            )
            if prompt_ids.shape[-1] <= self._settings.prompt_max_tokens:
                return prompt_ids
        raise ValueError("ASR context cannot fit in the configured prompt token cap")

    @staticmethod
    def _ensure_batched_audio(model_outputs: list[dict[str, Any]]) -> None:
        """Work around Kotoba v2.1 indexing local audio as a batch."""
        import numpy as np

        for output in model_outputs:
            audio = np.asarray(output["audio_array"])
            if not audio.flags.writeable:
                audio = audio.copy()
            if audio.ndim == 1:
                output["audio_array"] = audio[np.newaxis, :]
            else:
                output["audio_array"] = audio


class KotobaDiarizedTransformersBackend:
    """Kotoba v2.2 with its documented Japanese speaker-diarization stack."""

    def __init__(
        self,
        model_path: Path,
        settings: TranscriptionSettings,
        diarization_pipeline: Path,
        diarization_segmentation: Path,
        diarization_embedding: Path,
        diarization_japanese_segmentation: Path,
        cache_dir: Path,
        speaker_count: int | None = None,
    ) -> None:
        paths = (
            model_path,
            diarization_pipeline,
            diarization_segmentation,
            diarization_embedding,
            diarization_japanese_segmentation,
        )
        missing = [path for path in paths if not path.is_dir() or not any(path.iterdir())]
        if missing:
            raise FileNotFoundError(
                "Kotoba v2.2 model assets are missing: "
                + ", ".join(str(path) for path in missing)
            )
        if speaker_count is not None and speaker_count < 1:
            raise ValueError("speaker count must be positive or automatic")

        cache_dir.mkdir(parents=True, exist_ok=True)
        modules_cache = cache_dir / "modules"
        modules_cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache_dir)
        os.environ["HF_MODULES_CACHE"] = str(modules_cache)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["PYANNOTE_METRICS_ENABLED"] = "0"

        import torch
        import transformers.dynamic_module_utils as dynamic_modules
        from transformers import AutoProcessor, pipeline

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Kotoba-Whisper in this MVP")

        dynamic_modules.HF_MODULES_CACHE = str(modules_cache)
        self._torch = torch
        self._settings = settings
        self._speaker_count = speaker_count
        self._device = settings.device + ":0"
        self._processor = AutoProcessor.from_pretrained(
            str(model_path),
            cache_dir=str(cache_dir),
            local_files_only=True,
            trust_remote_code=True,
        )
        local_diarization_config = self._write_local_diarization_config(
            diarization_pipeline,
            diarization_segmentation,
            diarization_embedding,
            cache_dir,
        )
        self._pipeline = pipeline(
            model=str(model_path),
            torch_dtype=torch.float16,
            device=self._device,
            device_pyannote=self._device,
            model_kwargs={"attn_implementation": settings.attention},
            model_pyannote=str(local_diarization_config),
            model_diarizers=str(diarization_japanese_segmentation),
            trust_remote_code=True,
        )
        self._pipeline.feature_extractor.return_attention_mask = True
        self._pipeline.model.generation_config.forced_decoder_ids = None

        def postprocess(
            model_outputs: list[dict[str, Any]], **_: Any
        ) -> dict[str, Any]:
            return self.decode_speaker_outputs(
                model_outputs,
                tokenizer=self._pipeline.tokenizer,
                feature_extractor=self._pipeline.feature_extractor,
                model=self._pipeline.model,
                silence_padding_seconds=settings.silence_padding_seconds,
            )

        self._pipeline.postprocess = postprocess

    def transcribe(
        self, path: Path, prompt: str, batch_size: int
    ) -> dict[str, Any]:
        generate_kwargs: dict[str, Any] = {
            "language": self._settings.language,
            "task": "transcribe",
            "condition_on_prev_tokens": self._settings.condition_on_prev_tokens,
        }
        if prompt.strip():
            generate_kwargs["prompt_ids"] = self._fit_prompt_ids(prompt).to(
                self._device
            )
        options: dict[str, Any] = {}
        if self._speaker_count is not None:
            options["num_speakers"] = self._speaker_count
        return self._pipeline(
            str(path),
            chunk_length_s=self._settings.chunk_length_seconds,
            stride_length_s=self._settings.stride_length_seconds,
            batch_size=batch_size,
            add_punctuation=False,
            add_silence_start=self._settings.silence_padding_seconds,
            add_silence_end=self._settings.silence_padding_seconds,
            generate_kwargs=generate_kwargs,
            **options,
        )

    def clear_cuda_cache(self) -> None:
        self._torch.cuda.empty_cache()

    def _fit_prompt_ids(self, prompt: str) -> Any:
        prompt_ids = self._processor.get_prompt_ids(prompt, return_tensors="pt")
        return prompt_ids[:, : self._settings.prompt_max_tokens]

    @staticmethod
    def _write_local_diarization_config(
        pipeline_path: Path,
        segmentation_path: Path,
        embedding_path: Path,
        cache_dir: Path,
    ) -> Path:
        source = pipeline_path / "config.yaml"
        if not source.is_file():
            raise FileNotFoundError(f"diarization config is missing: {source}")
        segmentation_checkpoint = segmentation_path / "pytorch_model.bin"
        embedding_checkpoint = embedding_path / "pytorch_model.bin"
        for label, checkpoint in (
            ("segmentation", segmentation_checkpoint),
            ("embedding", embedding_checkpoint),
        ):
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"local diarization {label} checkpoint is missing: {checkpoint}"
                )

        config = yaml.safe_load(source.read_text(encoding="utf-8"))
        params = config["pipeline"]["params"]
        cache_dir.mkdir(parents=True, exist_ok=True)

        # pyannote 3.3 chooses the WeSpeaker ONNX loader from the path name.
        # The downloaded pyannote snapshot is a PyTorch checkpoint, so give it
        # a neutral local filename and let pyannote's local-model fallback load it.
        local_embedding_checkpoint = cache_dir / "speaker-embedding.bin"
        if (
            not local_embedding_checkpoint.is_file()
            or local_embedding_checkpoint.stat().st_size
            != embedding_checkpoint.stat().st_size
        ):
            shutil.copy2(embedding_checkpoint, local_embedding_checkpoint)

        params["segmentation"] = str(segmentation_checkpoint.resolve())
        params["embedding"] = str(local_embedding_checkpoint.resolve())
        destination = cache_dir / "speaker-diarization-local.yaml"
        destination.write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return destination

    @staticmethod
    def decode_speaker_outputs(
        model_outputs: Sequence[dict[str, Any]],
        *,
        tokenizer: Any,
        feature_extractor: Any,
        model: Any,
        silence_padding_seconds: float,
    ) -> dict[str, Any]:
        chunks: list[dict[str, Any]] = []
        time_precision = (
            feature_extractor.chunk_length / model.config.max_source_positions
        )
        grouped_outputs: dict[
            tuple[str, tuple[float, float]], list[dict[str, Any]]
        ] = {}
        for output in model_outputs:
            span = tuple(float(value) for value in output["speaker_span"])
            key = (str(output["speaker_id"]), (span[0], span[1]))
            grouped_outputs.setdefault(key, []).append(output)

        for (speaker_id, (span_start, span_end)), outputs in grouped_outputs.items():
            _, decoded = tokenizer._decode_asr(
                outputs,
                return_language=False,
                return_timestamps=True,
                time_precision=time_precision,
            )
            span_duration = span_end - span_start
            for item in decoded.get("chunks", []):
                timestamp = item.get("timestamp")
                if not timestamp or len(timestamp) != 2 or None in timestamp:
                    continue
                local_start = max(
                    0.0, float(timestamp[0]) - silence_padding_seconds
                )
                local_end = min(
                    span_duration,
                    max(0.0, float(timestamp[1]) - silence_padding_seconds),
                )
                text = str(item.get("text", "")).strip()
                if not text or local_end <= local_start:
                    continue
                chunks.append(
                    {
                        "timestamp": (
                            round(span_start + local_start, 3),
                            round(span_start + local_end, 3),
                        ),
                        "speaker_id": speaker_id,
                        "text": text,
                    }
                )
        chunks.sort(key=lambda item: (item["timestamp"][0], item["timestamp"][1]))
        return {
            "chunks": chunks,
            "speaker_ids": sorted({item["speaker_id"] for item in chunks}),
        }


class KotobaQualityFirstBackend:
    """Continuous Kotoba v2.2 ASR with independent Japanese diarization."""

    def __init__(
        self,
        model_path: Path,
        settings: TranscriptionSettings,
        diarization_pipeline: Path,
        diarization_segmentation: Path,
        diarization_embedding: Path,
        diarization_japanese_segmentation: Path,
        cache_dir: Path,
        speaker_count: int | None = None,
        progress: ProgressCallback | None = None,
    ) -> None:
        paths = (
            model_path,
            diarization_pipeline,
            diarization_segmentation,
            diarization_embedding,
            diarization_japanese_segmentation,
        )
        missing = [path for path in paths if not path.is_dir() or not any(path.iterdir())]
        if missing:
            raise FileNotFoundError(
                "Kotoba v2.2 model assets are missing: "
                + ", ".join(str(path) for path in missing)
            )
        if speaker_count is not None and speaker_count < 1:
            raise ValueError("speaker count must be positive or automatic")

        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache_dir)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["PYANNOTE_METRICS_ENABLED"] = "0"

        import torch
        from diarizers import SegmentationModel
        from pyannote.audio import Pipeline as PyannotePipeline
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Kotoba-Whisper in this MVP")

        self._torch = torch
        self._settings = settings
        self._speaker_count = speaker_count
        self.progress = progress or no_progress
        self._device = settings.device + ":0"
        self._processor = AutoProcessor.from_pretrained(
            str(model_path),
            cache_dir=str(cache_dir),
            local_files_only=True,
        )
        self._processor.feature_extractor.return_attention_mask = True
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            str(model_path),
            cache_dir=str(cache_dir),
            local_files_only=True,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            attn_implementation=settings.attention,
        ).to(self._device)
        model.generation_config.forced_decoder_ids = None
        self._asr_pipeline = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=self._processor.tokenizer,
            feature_extractor=self._processor.feature_extractor,
            torch_dtype=torch.float16,
            device=self._device,
        )

        local_diarization_config = (
            KotobaDiarizedTransformersBackend._write_local_diarization_config(
                diarization_pipeline,
                diarization_segmentation,
                diarization_embedding,
                cache_dir,
            )
        )
        self._diarization_pipeline = PyannotePipeline.from_pretrained(
            str(local_diarization_config)
        ).to(torch.device(self._device))
        self._diarization_pipeline._segmentation.model = (
            SegmentationModel()
            .from_pretrained(str(diarization_japanese_segmentation))
            .to_pyannote_model()
            .to(torch.device(self._device))
        )

    def transcribe(
        self, path: Path, prompt: str, batch_size: int
    ) -> dict[str, Any]:
        generate_kwargs: dict[str, Any] = {
            "language": self._settings.language,
            "task": "transcribe",
            "num_beams": self._settings.num_beams,
        }
        if self._settings.decoding_mode == "chunked":
            generate_kwargs["temperature"] = self._settings.temperatures[0]
        else:
            generate_kwargs.update(
                condition_on_prev_tokens=self._settings.condition_on_prev_tokens,
                temperature=self._settings.temperatures,
                compression_ratio_threshold=(
                    self._settings.compression_ratio_threshold
                ),
                logprob_threshold=self._settings.logprob_threshold,
                no_speech_threshold=self._settings.no_speech_threshold,
            )
        if prompt.strip():
            generate_kwargs["prompt_ids"] = self._fit_prompt_ids(prompt).to(
                self._device
            )
        pipeline_kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "return_timestamps": True,
            "generate_kwargs": generate_kwargs,
        }
        if self._settings.decoding_mode == "chunked":
            pipeline_kwargs.update(
                chunk_length_s=self._settings.chunk_length_seconds,
                stride_length_s=self._settings.stride_length_seconds,
            )
        report = getattr(self, "progress", no_progress)
        report(f"Running continuous Kotoba ASR at batch size {batch_size}.")
        result = self._asr_pipeline(str(path), **pipeline_kwargs)
        report("Kotoba decoding complete. Running speaker diarization.")
        turns = self._diarize(path)
        chunks = self.assign_speakers(
            result.get("chunks", []),
            turns,
            audio_duration=getattr(self, "_last_audio_duration", None),
        )
        recovered_timestamps = sum(
            bool(item.pop("_timestamp_end_inferred", False)) for item in chunks
        )
        if recovered_timestamps:
            report(
                f"Recovered {recovered_timestamps} ASR segment end timestamp(s) "
                "from neighboring timing information."
            )
        report(
            f"Diarization complete: {len(turns)} speaker turn(s), "
            f"{len(chunks)} ASR segment(s)."
        )
        return {
            "chunks": chunks,
            "speaker_ids": sorted(
                {
                    str(item["speaker_id"])
                    for item in chunks
                    if item.get("speaker_id") is not None
                }
            ),
        }

    def _diarize(self, path: Path) -> list[SpeakerTurn]:
        import torchaudio

        waveform, sampling_rate = torchaudio.load(str(path))
        self._last_audio_duration = waveform.shape[-1] / sampling_rate
        annotation = self._diarization_pipeline(
            {
                "waveform": waveform.to(self._device),
                "sample_rate": sampling_rate,
            },
            **self._diarization_options(),
        )
        turns = [
            SpeakerTurn(float(turn.start), float(turn.end), str(speaker_id))
            for turn, _, speaker_id in annotation.itertracks(yield_label=True)
            if turn.end > turn.start
        ]
        return sorted(turns, key=lambda item: (item.start, item.end, item.speaker_id))

    def _diarization_options(self) -> dict[str, int]:
        return (
            {"num_speakers": self._speaker_count}
            if self._speaker_count is not None
            else {}
        )

    def clear_cuda_cache(self) -> None:
        self._torch.cuda.empty_cache()

    def _fit_prompt_ids(self, prompt: str) -> Any:
        prompt_ids = self._processor.get_prompt_ids(prompt, return_tensors="pt")
        return prompt_ids[:, : self._settings.prompt_max_tokens]

    @staticmethod
    def assign_speakers(
        chunks: Sequence[dict[str, Any]],
        turns: Sequence[SpeakerTurn],
        audio_duration: float | None = None,
    ) -> list[dict[str, Any]]:
        assigned: list[dict[str, Any]] = []
        for index, chunk in enumerate(chunks):
            timestamp = chunk.get("timestamp")
            if not timestamp or len(timestamp) != 2:
                raise ValueError("ASR returned a malformed timestamp")
            if timestamp[0] is None:
                raise ValueError("ASR returned a timestamp without a start")
            start = float(timestamp[0])
            inferred_end = timestamp[1] is None
            end = (
                KotobaQualityFirstBackend._infer_missing_timestamp_end(
                    chunks,
                    index,
                    start,
                    turns,
                    audio_duration,
                )
                if inferred_end
                else float(timestamp[1])
            )
            if end <= start:
                continue

            overlaps: list[tuple[SpeakerTurn, float, float, float]] = []
            for turn in turns:
                overlap_start = max(start, turn.start)
                overlap_end = min(end, turn.end)
                duration = overlap_end - overlap_start
                if duration > 0:
                    overlaps.append((turn, overlap_start, overlap_end, duration))

            speaker_id: str | None = None
            refined_start, refined_end = start, end
            if overlaps:
                totals: dict[str, float] = {}
                for turn, _, _, duration in overlaps:
                    totals[turn.speaker_id] = totals.get(turn.speaker_id, 0.0) + duration
                speaker_id = min(totals, key=lambda item: (-totals[item], item))
                refined_start = min(item[1] for item in overlaps)
                refined_end = max(item[2] for item in overlaps)

            assigned_chunk = {
                **chunk,
                "timestamp": (round(refined_start, 3), round(refined_end, 3)),
                "speaker_id": speaker_id,
            }
            if inferred_end:
                assigned_chunk["_timestamp_end_inferred"] = True
            assigned.append(assigned_chunk)
        assigned.sort(key=lambda item: (item["timestamp"][0], item["timestamp"][1]))
        return assigned

    @staticmethod
    def _infer_missing_timestamp_end(
        chunks: Sequence[dict[str, Any]],
        index: int,
        start: float,
        turns: Sequence[SpeakerTurn],
        audio_duration: float | None,
    ) -> float:
        for following in chunks[index + 1 :]:
            timestamp = following.get("timestamp")
            if timestamp and len(timestamp) == 2 and timestamp[0] is not None:
                following_start = float(timestamp[0])
                if following_start > start:
                    return following_start

        enclosing_turn_ends = [
            turn.end
            for turn in turns
            if turn.start <= start + 0.5 and turn.end > start
        ]
        if enclosing_turn_ends:
            return max(enclosing_turn_ends)
        if audio_duration is not None and audio_duration > start:
            return audio_duration

        later_turn_ends = [turn.end for turn in turns if turn.end > start]
        if later_turn_ends:
            return min(later_turn_ends)
        raise ValueError(
            "ASR returned no end timestamp and no later boundary was available"
        )


class JapaneseTranscriber:
    def __init__(
        self,
        settings: TranscriptionSettings,
        backend: ASRBackend,
        punctuator: PunctuationBackend | None = None,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.settings = settings
        self.backend = backend
        self.punctuator = punctuator
        self.progress = progress or no_progress

    def transcribe(
        self, chunks: Sequence[Chunk], context: IdolContext
    ) -> list[Segment]:
        return list(self.transcribe_detailed(chunks, context).segments)

    def transcribe_detailed(
        self, chunks: Sequence[Chunk], context: IdolContext
    ) -> TranscriptionResult:
        prompt = (
            build_asr_prompt(context, self.settings.prompt_max_chars)
            if self.settings.prompt_enabled
            else ""
        )
        raw_segments: list[Segment] = []
        for index, chunk in enumerate(chunks, 1):
            self.progress(
                f"Transcribing audio chunk {index}/{len(chunks)} "
                f"({chunk.duration:.1f}s)."
            )
            raw_count = len(raw_segments)
            result = self._transcribe_with_batch_fallback(chunk.path, prompt)
            local_chunks = result.get("chunks", [])
            for item in local_chunks:
                text = str(item.get("text", "")).strip()
                if not text.strip():
                    continue
                timestamp = item.get("timestamp")
                if not timestamp or len(timestamp) != 2 or None in timestamp:
                    raise ValueError("ASR returned an incomplete timestamp")
                start = chunk.t_offset + float(timestamp[0])
                end = chunk.t_offset + float(timestamp[1])
                speaker_id = item.get("speaker_id")
                segment = Segment(
                    start=start,
                    end=end,
                    text=text.strip(),
                    speaker_id=str(speaker_id) if speaker_id is not None else None,
                )
                raw_segments.append(segment)
            self.progress(
                f"Audio chunk {index}/{len(chunks)} complete: "
                f"{len(raw_segments) - raw_count} raw segment(s)."
            )

        raw_segments.sort(key=lambda item: (item.start, item.end))
        accepted: list[Segment] = []
        rejected: list[RejectedSegment] = []
        for segment in raw_segments:
            reason = self._plausibility_rejection_reason(segment)
            if reason is None:
                accepted.append(segment)
            else:
                rejected.append(RejectedSegment(segment, reason))

        texts = [segment.text for segment in accepted]
        if self.punctuator and texts:
            self.progress(f"Applying Japanese punctuation to {len(texts)} segment(s).")
            punctuated = self.punctuator.punctuate(texts)
            if len(punctuated) == len(texts):
                texts = punctuated
        segments = [
            Segment(
                segment.start,
                segment.end,
                text.strip(),
                segment.speaker_id,
            )
            for segment, text in zip(accepted, texts)
            if text.strip()
        ]

        segments = self._deduplicate_same_speaker(segments)
        segments = [
            part for segment in segments for part in self._split_overlong(segment)
        ]
        segments.sort(key=lambda item: (item.start, item.end))
        for previous, current in zip(segments, segments[1:]):
            if current.start < previous.start:
                raise ValueError("ASR segments are not chronological")
        return TranscriptionResult(
            raw_segments=tuple(raw_segments),
            segments=tuple(segments),
            rejected_segments=tuple(rejected),
        )

    def _plausibility_rejection_reason(self, segment: Segment) -> str | None:
        character_count = len(_normalize_asr_text(segment.text))
        if character_count < self.settings.minimum_hallucination_filter_characters:
            return None
        duration = segment.end - segment.start
        characters_per_second = character_count / duration
        maximum = self.settings.max_japanese_characters_per_second
        if characters_per_second <= maximum:
            return None
        return (
            "implausible_text_rate: "
            f"{characters_per_second:.2f} chars/s exceeds {maximum:.2f}"
        )

    def _transcribe_with_batch_fallback(
        self, path: Path, prompt: str
    ) -> dict[str, Any]:
        for index, batch_size in enumerate(self.settings.batch_sizes):
            try:
                return self.backend.transcribe(path, prompt, batch_size)
            except RuntimeError as error:
                is_oom = "out of memory" in str(error).lower()
                if not is_oom or index == len(self.settings.batch_sizes) - 1:
                    raise
                next_batch_size = self.settings.batch_sizes[index + 1]
                self.progress(
                    f"CUDA OOM at ASR batch size {batch_size}; "
                    f"retrying with batch size {next_batch_size}."
                )
                clear_cache = getattr(self.backend, "clear_cuda_cache", None)
                if clear_cache:
                    clear_cache()
        raise AssertionError("batch fallback exhausted without a result")

    def _split_overlong(self, segment: Segment) -> list[Segment]:
        duration = segment.end - segment.start
        requested_parts = max(
            1,
            math.ceil(duration / self.settings.max_segment_duration_seconds),
            math.ceil(len(segment.text) / self.settings.max_segment_characters),
        )
        possible_parts = max(
            1,
            int(duration / self.settings.minimum_segment_duration_seconds),
        )
        part_count = min(requested_parts, possible_parts, len(segment.text))
        if part_count == 1:
            return [segment]

        parts = _split_text(segment.text, part_count)
        total_chars = sum(len(part) for part in parts)
        output: list[Segment] = []
        cursor = segment.start
        elapsed_chars = 0
        for index, part in enumerate(parts):
            elapsed_chars += len(part)
            end = (
                segment.end
                if index == len(parts) - 1
                else segment.start + duration * elapsed_chars / total_chars
            )
            output.append(Segment(cursor, end, part, segment.speaker_id))
            cursor = end
        return output

    @classmethod
    def _deduplicate_same_speaker(
        cls, segments: Sequence[Segment]
    ) -> list[Segment]:
        output: list[Segment] = []
        for segment in segments:
            duplicate_index = next(
                (
                    index
                    for index in range(len(output) - 1, -1, -1)
                    if cls._is_same_speaker_duplicate(output[index], segment)
                ),
                None,
            )
            if duplicate_index is None:
                output.append(segment)
                continue
            if len(_normalize_asr_text(segment.text)) > len(
                _normalize_asr_text(output[duplicate_index].text)
            ):
                output[duplicate_index] = segment
        return output

    @staticmethod
    def _is_same_speaker_duplicate(left: Segment, right: Segment) -> bool:
        if not left.speaker_id or left.speaker_id != right.speaker_id:
            return False
        overlap = max(0.0, min(left.end, right.end) - max(left.start, right.start))
        shortest = min(left.end - left.start, right.end - right.start)
        if shortest <= 0 or overlap / shortest < 0.8:
            return False
        left_text = _normalize_asr_text(left.text)
        right_text = _normalize_asr_text(right.text)
        if not left_text or not right_text:
            return False
        return SequenceMatcher(None, left_text, right_text).ratio() >= 0.9


def _split_text(text: str, part_count: int) -> list[str]:
    parts: list[str] = []
    remaining = text
    strong = "。！？!?"
    weak = "、,"
    for remaining_parts in range(part_count, 1, -1):
        desired = max(1, round(len(remaining) / remaining_parts))
        lower = max(1, desired // 2)
        upper = min(len(remaining) - (remaining_parts - 1), desired * 2)
        candidates = range(lower, upper + 1)

        boundary = _nearest_boundary(remaining, candidates, desired, strong)
        if boundary is None:
            boundary = _nearest_boundary(remaining, candidates, desired, weak)
        if boundary is None:
            boundary = desired
        parts.append(remaining[:boundary].strip())
        remaining = remaining[boundary:].strip()
    parts.append(remaining)
    return [part for part in parts if part]


def _normalize_asr_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return re.sub(r"[^一-龯ぁ-んァ-ヶーA-Za-z0-9]", "", normalized)


def _nearest_boundary(
    text: str, candidates: Sequence[int], desired: int, punctuation: str
) -> int | None:
    matches = [index for index in candidates if text[index - 1] in punctuation]
    return min(matches, key=lambda index: abs(index - desired)) if matches else None
