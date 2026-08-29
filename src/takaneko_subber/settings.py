from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class TranscriptionSettings:
    model: str
    fallback_model: str
    language: str
    device: str
    compute_type: str
    condition_on_previous_text: bool


@dataclass(frozen=True, slots=True)
class TranslationSettings:
    model_path: Path
    comparison_model_path: Path
    batch_size: int
    context_size: int
    gpu_layers: str
    fit: bool
    flash_attention: bool
    cache_type_k: str
    cache_type_v: str
    parallel_slots: int
    host: str
    port: int


@dataclass(frozen=True, slots=True)
class Settings:
    config_path: Path
    paths: ToolPaths
    transcription: TranscriptionSettings
    translation: TranslationSettings
    raw: dict[str, Any]

    def validate_local_assets(self) -> None:
        missing: list[str] = []
        for executable in (self.paths.ffmpeg, self.paths.ffprobe):
            if shutil.which(executable) is None:
                missing.append(executable)
        for path in (
            self.paths.llama_server,
            self.paths.context,
            self.translation.model_path,
            self.translation.comparison_model_path,
        ):
            if not path.is_file():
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
        ),
        transcription=TranscriptionSettings(
            model=transcription["model"],
            fallback_model=transcription["fallback_model"],
            language=transcription["language"],
            device=transcription["device"],
            compute_type=transcription["compute_type"],
            condition_on_previous_text=transcription[
                "condition_on_previous_text"
            ],
        ),
        translation=TranslationSettings(
            model_path=_resolve(base_dir, translation["model_path"]),
            comparison_model_path=_resolve(
                base_dir, translation["comparison_model_path"]
            ),
            batch_size=translation["batch_size"],
            context_size=translation["context_size"],
            gpu_layers=translation["gpu_layers"],
            fit=translation["fit"],
            flash_attention=translation["flash_attention"],
            cache_type_k=translation["cache_type_k"],
            cache_type_v=translation["cache_type_v"],
            parallel_slots=translation["parallel_slots"],
            host=translation["host"],
            port=translation["port"],
        ),
        raw=raw,
    )
    _validate_settings(settings)
    return settings


def _validate_settings(settings: Settings) -> None:
    if settings.transcription.language != "ja":
        raise ValueError("MVP transcription language must be 'ja'")
    if settings.translation.batch_size < 1:
        raise ValueError("translation batch size must be positive")
    if settings.translation.context_size < 512:
        raise ValueError("translation context size is too small")
    if settings.translation.gpu_layers != "all":
        raise ValueError("MVP translation must keep all model layers on the GPU")
    if settings.translation.fit:
        raise ValueError("automatic model fitting must stay disabled")

