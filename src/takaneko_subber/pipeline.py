from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
from typing import Protocol, Sequence

from .contracts import Chunk, Segment, TranslatedSegment
from .idol_context import IdolContext, load_idol_context
from .llama_server import LlamaServer
from .preprocess import Preprocessor
from .progress import ProgressCallback, no_progress
from .settings import Settings
from .subtitle import SubtitleWriter
from .transcribe import (
    JapaneseTranscriber,
    KotobaQualityFirstBackend,
    LocalJapanesePunctuator,
)
from .translate import LocalTranslator


class PreprocessStage(Protocol):
    def run(self, input_path: str | Path) -> list[Chunk]: ...


class TranscriptionStage(Protocol):
    def transcribe(self, chunks: Sequence[Chunk], context: IdolContext) -> list[Segment]: ...


class TranslationStage(Protocol):
    def translate(self, segments: Sequence[Segment]) -> list[TranslatedSegment]: ...


class SerializationStage(Protocol):
    def write(
        self, segments: Sequence[TranslatedSegment], output_path: str | Path
    ) -> Path: ...


@dataclass(frozen=True, slots=True)
class PipelineResult:
    output_path: Path
    chunk_count: int
    segment_count: int
    review_path: Path | None = None
    source_subtitle_path: Path | None = None
    raw_source_subtitle_path: Path | None = None


class Pipeline:
    """Deterministic stage orchestration used by tests and alternate front ends."""

    def __init__(
        self,
        preprocessor: PreprocessStage,
        transcriber: TranscriptionStage,
        translator: TranslationStage,
        writer: SerializationStage,
        context: IdolContext,
    ) -> None:
        self.preprocessor = preprocessor
        self.transcriber = transcriber
        self.translator = translator
        self.writer = writer
        self.context = context

    def run(self, input_path: str | Path, output_path: str | Path) -> PipelineResult:
        chunks = self.preprocessor.run(input_path)
        segments = self.transcriber.transcribe(chunks, self.context)
        translated = self.translator.translate(segments)
        path = self.writer.write(translated, output_path)
        return PipelineResult(path, len(chunks), len(translated))


class LocalPipeline:
    """Production pipeline that keeps only one GPU model resident at a time."""

    def __init__(
        self,
        settings: Settings,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.settings = settings
        self.progress = progress or no_progress

    def run(
        self,
        input_path: str | Path,
        output_path: str | Path,
        speaker_count: int | None = None,
    ) -> PipelineResult:
        self.progress("Validating configuration and local model assets.")
        self.settings.validate_local_assets(require_asr=True)
        self.progress("Local assets are ready. Starting media preprocessing.")
        context = load_idol_context(self.settings.paths.context)
        preprocessor = Preprocessor(
            ffmpeg=self.settings.paths.ffmpeg,
            ffprobe=self.settings.paths.ffprobe,
            work_dir=self.settings.paths.work_dir,
            audio=self.settings.audio,
            chunking=self.settings.chunking,
            progress=self.progress,
        )
        chunks = preprocessor.run(input_path)

        self.progress("Loading Kotoba ASR, Japanese diarization, and punctuation models.")
        backend = KotobaQualityFirstBackend(
            self.settings.paths.asr_model,
            self.settings.transcription,
            self.settings.paths.diarization_pipeline,
            self.settings.paths.diarization_segmentation,
            self.settings.paths.diarization_embedding,
            self.settings.paths.diarization_japanese_segmentation,
            self.settings.paths.work_dir / "huggingface-v2.2",
            speaker_count,
            progress=self.progress,
        )
        punctuator = LocalJapanesePunctuator(self.settings.paths.punctuation_model)
        self.progress("Japanese speech models are loaded.")
        transcriber = JapaneseTranscriber(
            self.settings.transcription,
            backend,
            punctuator,
            progress=self.progress,
        )
        transcription = transcriber.transcribe_detailed(chunks, context)
        segments = list(transcription.segments)
        self.progress(
            "Japanese processing complete: "
            f"{len(transcription.raw_segments)} raw, "
            f"{len(transcription.rejected_segments)} rejected, "
            f"{len(segments)} processed segment(s)."
        )
        job_dir = self.settings.paths.work_dir / Path(input_path).resolve().stem
        self._write_json(
            job_dir / "japanese-raw-segments.json",
            [self._segment_payload(item) for item in transcription.raw_segments],
        )
        self._write_json(
            job_dir / "japanese-rejected-segments.json",
            [
                {
                    **self._segment_payload(item.segment),
                    "reason": item.reason,
                }
                for item in transcription.rejected_segments
            ],
        )
        self._write_json(
            job_dir / "japanese-segments.json",
            [self._segment_payload(item) for item in segments],
        )
        self._write_json(
            job_dir / "transcription-settings.json",
            self._transcription_settings_payload(speaker_count),
        )
        (job_dir / "japanese.srt").unlink(missing_ok=True)
        writer = SubtitleWriter(self.settings.raw["output"]["encoding"])
        raw_source_subtitle_path = writer.write_source(
            transcription.raw_segments,
            self._sidecar_path(output_path, "jp_raw"),
        )
        source_subtitle_path = writer.write_source(
            segments,
            self._sidecar_path(output_path, "jp"),
        )
        self.progress(
            "Japanese review subtitles written: "
            f"{raw_source_subtitle_path} and {source_subtitle_path}."
        )

        self.progress("Releasing ASR models and CUDA memory.")
        del transcriber, punctuator, backend
        gc.collect()
        self._clear_cuda_cache()

        self.progress("Starting the local Qwen translation server.")
        with LlamaServer(
            self.settings.paths.llama_server,
            self.settings.translation,
            self.settings.paths.work_dir,
        ) as server:
            self.progress("Qwen is ready. Starting Japanese-to-English translation.")
            translator = LocalTranslator(
                self.settings.translation,
                context,
                server,
                progress=self.progress,
            )
            translated = translator.translate(segments)

        review_path = job_dir / "review-segments.json"
        self._write_json(
            review_path,
            [
                {
                    "start": item.start,
                    "end": item.end,
                    "source_text": item.source_text,
                    "translated_text": item.translated_text,
                    "speaker_id": item.speaker_id,
                }
                for item in translated
            ],
        )

        self.progress("Serializing and validating the English SRT.")
        path = writer.write(translated, output_path)
        self.progress(f"English subtitles written to {path}.")
        return PipelineResult(
            path,
            len(chunks),
            len(translated),
            review_path,
            source_subtitle_path,
            raw_source_subtitle_path,
        )

    @staticmethod
    def _sidecar_path(output_path: str | Path, label: str) -> Path:
        path = Path(output_path).resolve()
        return path.with_name(f"{path.stem}_{label}{path.suffix}")

    @staticmethod
    def _segment_payload(item: Segment) -> dict[str, object]:
        return {
            "start": item.start,
            "end": item.end,
            "text": item.text,
            "speaker_id": item.speaker_id,
        }

    def _transcription_settings_payload(
        self, speaker_count: int | None
    ) -> dict[str, object]:
        return {
            "config_path": str(self.settings.config_path),
            "asr_model_path": str(self.settings.paths.asr_model),
            "speaker_count": speaker_count if speaker_count is not None else "auto",
            "transcription": asdict(self.settings.transcription),
        }

    @staticmethod
    def _clear_cuda_cache() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @staticmethod
    def _write_json(path: Path, content: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(content, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
