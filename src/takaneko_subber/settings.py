from dataclasses import dataclass
import math
from pathlib import Path
import shutil
import tomllib
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolPaths:
    ffmpeg: str
    ffprobe: str
    llama_server: Path
    context: Path
    work_dir: Path
    asr_model: Path
    punctuation_model: Path
    diarization_pipeline: Path
    diarization_segmentation: Path
    diarization_embedding: Path
    diarization_japanese_segmentation: Path


@dataclass(frozen=True, slots=True)
class AudioSettings:
    sample_rate: int
    channels: int


@dataclass(frozen=True, slots=True)
class ChunkingSettings:
    target_duration_seconds: float
    silence_db: float
    silence_min_duration: float
    silence_search_window_seconds: float


@dataclass(frozen=True, slots=True)
class TranscriptionSettings:
    model_id: str
    language: str
    device: str
    torch_dtype: str
    attention: str
    decoding_mode: str
    condition_on_prev_tokens: bool
    stable_ts: bool
    chunk_length_seconds: float
    stride_length_seconds: float
    num_beams: int
    temperatures: tuple[float, ...]
    compression_ratio_threshold: float
    logprob_threshold: float
    no_speech_threshold: float
    silence_padding_seconds: float
    batch_sizes: tuple[int, ...]
    prompt_enabled: bool
    prompt_max_chars: int
    prompt_max_tokens: int
    max_segment_duration_seconds: float
    max_segment_characters: int
    minimum_segment_duration_seconds: float
    max_japanese_characters_per_second: float
    minimum_hallucination_filter_characters: int


@dataclass(frozen=True, slots=True)
class TranslationSettings:
    model_path: Path
    comparison_model_path: Path
    batch_size: int
    max_retries: int
    source_language: str
    target_language: str
    temperature: float
    top_p: float
    context_size: int
    gpu_layers: str
    fit: bool
    flash_attention: bool
    cache_type_k: str
    cache_type_v: str
    parallel_slots: int
    host: str
    port: int
    max_chars_per_line: int
    max_lines_per_block: int


@dataclass(frozen=True, slots=True)
class Settings:
    config_path: Path
    paths: ToolPaths
    audio: AudioSettings
    chunking: ChunkingSettings
    transcription: TranscriptionSettings
    translation: TranslationSettings
    raw: dict[str, Any]

    def validate_local_assets(self, *, require_asr: bool = True) -> None:
        missing: list[str] = []
        for executable in (self.paths.ffmpeg, self.paths.ffprobe):
            if shutil.which(executable) is None:
                missing.append(executable)
        for path in (
            self.paths.llama_server,
            self.paths.context,
            self.translation.model_path,
        ):
            if not path.is_file():
                missing.append(str(path))
        if require_asr:
            for path in (
                self.paths.asr_model,
                self.paths.punctuation_model,
                self.paths.diarization_pipeline,
                self.paths.diarization_segmentation,
                self.paths.diarization_embedding,
                self.paths.diarization_japanese_segmentation,
            ):
                if not path.is_dir() or not any(path.iterdir()):
                    missing.append(str(path))
        if missing:
            raise FileNotFoundError("missing local assets: " + ", ".join(missing))


def _resolve(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base_dir / path).resolve()


def load_settings(path: str | Path = "config.toml") -> Settings:
    config_path = Path(path).resolve()
    with config_path.open("rb") as config_file:
        raw = tomllib.load(config_file)

    base_dir = config_path.parent
    paths = raw["paths"]
    audio = raw["audio"]
    chunking = raw["chunking"]
    transcription = raw["transcription"]
    translation = raw["translation"]

    settings = Settings(
        config_path=config_path,
        paths=ToolPaths(
            ffmpeg=paths["ffmpeg"],
            ffprobe=paths["ffprobe"],
            llama_server=_resolve(base_dir, paths["llama_server"]),
            context=_resolve(base_dir, paths["context"]),
            work_dir=_resolve(base_dir, paths["work_dir"]),
            asr_model=_resolve(base_dir, paths["asr_model"]),
            punctuation_model=_resolve(base_dir, paths["punctuation_model"]),
            diarization_pipeline=_resolve(
                base_dir, paths["diarization_pipeline"]
            ),
            diarization_segmentation=_resolve(
                base_dir, paths["diarization_segmentation"]
            ),
            diarization_embedding=_resolve(
                base_dir, paths["diarization_embedding"]
            ),
            diarization_japanese_segmentation=_resolve(
                base_dir, paths["diarization_japanese_segmentation"]
            ),
        ),
        audio=AudioSettings(
            sample_rate=audio["sample_rate"],
            channels=audio["channels"],
        ),
        chunking=ChunkingSettings(
            target_duration_seconds=chunking["target_duration_seconds"],
            silence_db=chunking["silence_db"],
            silence_min_duration=chunking["silence_min_duration"],
            silence_search_window_seconds=chunking[
                "silence_search_window_seconds"
            ],
        ),
        transcription=TranscriptionSettings(
            model_id=transcription["model_id"],
            language=transcription["language"],
            device=transcription["device"],
            torch_dtype=transcription["torch_dtype"],
            attention=transcription["attention"],
            decoding_mode=transcription["decoding_mode"],
            condition_on_prev_tokens=transcription["condition_on_prev_tokens"],
            stable_ts=transcription["stable_ts"],
            chunk_length_seconds=transcription["chunk_length_seconds"],
            stride_length_seconds=transcription["stride_length_seconds"],
            num_beams=transcription["num_beams"],
            temperatures=tuple(transcription["temperatures"]),
            compression_ratio_threshold=transcription[
                "compression_ratio_threshold"
            ],
            logprob_threshold=transcription["logprob_threshold"],
            no_speech_threshold=transcription["no_speech_threshold"],
            silence_padding_seconds=transcription["silence_padding_seconds"],
            batch_sizes=tuple(transcription["batch_sizes"]),
            prompt_enabled=transcription["prompt_enabled"],
            prompt_max_chars=transcription["prompt_max_chars"],
            prompt_max_tokens=transcription["prompt_max_tokens"],
            max_segment_duration_seconds=transcription[
                "max_segment_duration_seconds"
            ],
            max_segment_characters=transcription["max_segment_characters"],
            minimum_segment_duration_seconds=transcription[
                "minimum_segment_duration_seconds"
            ],
            max_japanese_characters_per_second=transcription[
                "max_japanese_characters_per_second"
            ],
            minimum_hallucination_filter_characters=transcription[
                "minimum_hallucination_filter_characters"
            ],
        ),
        translation=TranslationSettings(
            model_path=_resolve(base_dir, translation["model_path"]),
            comparison_model_path=_resolve(
                base_dir, translation["comparison_model_path"]
            ),
            batch_size=translation["batch_size"],
            max_retries=translation["max_retries"],
            source_language=translation["source_language"],
            target_language=translation["target_language"],
            temperature=translation["temperature"],
            top_p=translation["top_p"],
            context_size=translation["context_size"],
            gpu_layers=translation["gpu_layers"],
            fit=translation["fit"],
            flash_attention=translation["flash_attention"],
            cache_type_k=translation["cache_type_k"],
            cache_type_v=translation["cache_type_v"],
            parallel_slots=translation["parallel_slots"],
            host=translation["host"],
            port=translation["port"],
            max_chars_per_line=translation["max_chars_per_line"],
            max_lines_per_block=translation["max_lines_per_block"],
        ),
        raw=raw,
    )
    _validate_settings(settings)
    return settings


def _validate_settings(settings: Settings) -> None:
    if settings.transcription.language != "ja":
        raise ValueError("MVP transcription language must be 'ja'")
    if settings.transcription.device != "cuda":
        raise ValueError("MVP ASR must run on CUDA without CPU offload")
    if settings.transcription.torch_dtype != "float16":
        raise ValueError("MVP ASR dtype must be float16")
    if settings.transcription.decoding_mode not in {"chunked", "sequential"}:
        raise ValueError("ASR decoding mode must be 'chunked' or 'sequential'")
    if (
        settings.transcription.decoding_mode == "chunked"
        and settings.transcription.condition_on_prev_tokens
    ):
        raise ValueError(
            "previous-token conditioning requires sequential ASR decoding"
        )
    if settings.transcription.stable_ts:
        raise ValueError("stable-ts is not part of the Kotoba v2.2 runtime")
    if settings.transcription.chunk_length_seconds <= 0:
        raise ValueError("ASR chunk length must be positive")
    if settings.transcription.stride_length_seconds < 0:
        raise ValueError("ASR stride length must be non-negative")
    if (
        settings.transcription.stride_length_seconds * 2
        >= settings.transcription.chunk_length_seconds
    ):
        raise ValueError("ASR stride must be less than half the chunk length")
    if settings.transcription.num_beams < 1:
        raise ValueError("ASR beam count must be positive")
    if not settings.transcription.temperatures:
        raise ValueError("ASR temperatures must not be empty")
    if not all(
        math.isfinite(value) and value >= 0
        for value in settings.transcription.temperatures
    ):
        raise ValueError("ASR temperatures must be finite and non-negative")
    if (
        settings.transcription.decoding_mode == "chunked"
        and len(settings.transcription.temperatures) != 1
    ):
        raise ValueError("ASR temperature fallback requires sequential decoding")
    if (
        settings.transcription.num_beams > 1
        and any(value > 0 for value in settings.transcription.temperatures)
    ):
        raise ValueError(
            "ASR beam search requires deterministic temperature [0.0]"
        )
    if (
        not math.isfinite(settings.transcription.compression_ratio_threshold)
        or settings.transcription.compression_ratio_threshold <= 0
    ):
        raise ValueError("ASR compression-ratio threshold must be positive")
    if (
        not math.isfinite(settings.transcription.logprob_threshold)
        or settings.transcription.logprob_threshold > 0
    ):
        raise ValueError("ASR log-probability threshold must be at most zero")
    if not 0 <= settings.transcription.no_speech_threshold <= 1:
        raise ValueError("ASR no-speech threshold must be between zero and one")
    if settings.transcription.silence_padding_seconds < 0:
        raise ValueError("ASR silence padding must be non-negative")
    if not settings.transcription.batch_sizes or any(
        value < 1 for value in settings.transcription.batch_sizes
    ):
        raise ValueError("ASR batch sizes must be positive")
    if any(
        current <= following
        for current, following in zip(
            settings.transcription.batch_sizes,
            settings.transcription.batch_sizes[1:],
        )
    ):
        raise ValueError("ASR batch fallback sizes must be strictly descending")
    if settings.transcription.max_japanese_characters_per_second <= 0:
        raise ValueError("maximum Japanese text rate must be positive")
    if settings.transcription.minimum_hallucination_filter_characters < 1:
        raise ValueError("hallucination filter character count must be positive")
    if settings.translation.batch_size < 1:
        raise ValueError("translation batch size must be positive")
    if settings.translation.context_size < 512:
        raise ValueError("translation context size is too small")
    if settings.translation.gpu_layers != "all":
        raise ValueError("MVP translation must keep all model layers on the GPU")
    if settings.translation.fit:
        raise ValueError("automatic model fitting must stay disabled")
