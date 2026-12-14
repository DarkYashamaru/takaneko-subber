from dataclasses import replace
from pathlib import Path
import re
import shutil

import pytest

from takaneko_subber.settings import load_settings
from takaneko_subber.transcribe import KotobaDiarizedTransformersBackend


def _candidate_config(
    tmp_path: Path, *replacements: tuple[str, str]
) -> Path:
    text = Path("config.toml").read_text(encoding="utf-8")
    for original, replacement in replacements:
        key = original.split("=", 1)[0].strip()
        text, count = re.subn(
            rf"(?m)^{re.escape(key)}\s*=.*$",
            replacement,
            text,
            count=1,
        )
        assert count == 1
    path = tmp_path / "candidate.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_local_configuration_resolves_and_validates() -> None:
    settings = load_settings("config.toml")

    settings.validate_local_assets(require_asr=False)
    assert settings.transcription.language == "ja"
    assert settings.transcription.device == "cuda"
    assert settings.transcription.model_id == "kotoba-tech/kotoba-whisper-v2.2"
    assert settings.transcription.decoding_mode == "chunked"
    assert settings.transcription.condition_on_prev_tokens is False
    transcription = settings.raw["transcription"]
    assert settings.transcription.chunk_length_seconds == transcription[
        "chunk_length_seconds"
    ]
    assert settings.transcription.stride_length_seconds == transcription[
        "stride_length_seconds"
    ]
    assert settings.transcription.num_beams == transcription["num_beams"]
    assert settings.transcription.temperatures == tuple(transcription["temperatures"])
    assert settings.transcription.compression_ratio_threshold == transcription[
        "compression_ratio_threshold"
    ]
    assert settings.transcription.logprob_threshold == transcription[
        "logprob_threshold"
    ]
    assert settings.transcription.no_speech_threshold == transcription[
        "no_speech_threshold"
    ]
    assert settings.transcription.stable_ts is False
    assert settings.transcription.silence_padding_seconds == 0.5
    assert settings.transcription.batch_sizes == (4, 2, 1)
    assert settings.transcription.prompt_enabled is False
    assert settings.transcription.prompt_max_tokens == 72
    assert settings.paths.asr_model.name == "kotoba-whisper-v2.2"
    assert settings.paths.diarization_pipeline.name == "speaker-diarization-3.1"
    assert settings.paths.diarization_japanese_segmentation.name == "callhome-jpn"
    assert settings.translation.gpu_layers == "all"
    assert settings.translation.fit is False
    assert settings.translation.context_size == 4096
    assert settings.translation.model_path.name == (
        "qwen2.5-7b-instruct-q4_k_m.gguf"
    )


def test_alternate_config_enables_sequential_previous_token_context(
    tmp_path: Path,
) -> None:
    path = _candidate_config(
        tmp_path,
        ('decoding_mode = "chunked"', 'decoding_mode = "sequential"'),
        (
            "condition_on_prev_tokens = false",
            "condition_on_prev_tokens = true",
        ),
        ("num_beams = 1", "num_beams = 1"),
        ("temperatures = [0.0]", "temperatures = [0.0, 0.2, 0.4, 0.6]"),
    )

    settings = load_settings(path)

    assert settings.config_path == path.resolve()
    assert settings.transcription.decoding_mode == "sequential"
    assert settings.transcription.condition_on_prev_tokens is True
    assert settings.transcription.temperatures == (0.0, 0.2, 0.4, 0.6)


@pytest.mark.parametrize(
    ("replacements", "message"),
    [
        (
            (('decoding_mode = "chunked"', 'decoding_mode = "unknown"'),),
            "decoding mode",
        ),
        ((('temperatures = [0.0]', "temperatures = []"),), "must not be empty"),
        (
            (("temperatures = [0.0]", "temperatures = [0.0, 0.2]"),),
            "fallback requires sequential",
        ),
        (
            (
                ('decoding_mode = "chunked"', 'decoding_mode = "sequential"'),
                ("num_beams = 1", "num_beams = 5"),
                ("temperatures = [0.0]", "temperatures = [0.0, 0.2]"),
            ),
            "beam search",
        ),
        (
            (("compression_ratio_threshold = 1.35", "compression_ratio_threshold = 0"),),
            "compression-ratio",
        ),
        (
            (("logprob_threshold = -1.0", "logprob_threshold = 0.1"),),
            "log-probability",
        ),
        (
            (("no_speech_threshold = 0.6", "no_speech_threshold = 1.1"),),
            "no-speech",
        ),
        (
            (("condition_on_prev_tokens = false", "condition_on_prev_tokens = true"),),
            "requires sequential",
        ),
    ],
)
def test_invalid_asr_quality_settings_fail_clearly(
    tmp_path: Path,
    replacements: tuple[tuple[str, str], ...],
    message: str,
) -> None:
    path = _candidate_config(tmp_path, *replacements)

    with pytest.raises(ValueError, match=message):
        load_settings(path)


def test_asr_asset_validation_requires_every_local_diarization_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings("config.toml")
    monkeypatch.setattr(shutil, "which", lambda executable: executable)

    required_files = {
        "llama_server": tmp_path / "llama-server.exe",
        "context": tmp_path / "context.yaml",
    }
    for path in required_files.values():
        path.write_text("ready", encoding="utf-8")
    translation_model = tmp_path / "translator.gguf"
    translation_model.write_text("ready", encoding="utf-8")

    model_dirs = {
        "asr_model": tmp_path / "asr",
        "punctuation_model": tmp_path / "punctuation",
        "diarization_pipeline": tmp_path / "pipeline",
        "diarization_segmentation": tmp_path / "segmentation",
        "diarization_embedding": tmp_path / "embedding",
        "diarization_japanese_segmentation": tmp_path / "japanese",
    }
    for path in model_dirs.values():
        path.mkdir()
        (path / "model.ready").write_text("ready", encoding="utf-8")

    paths = replace(settings.paths, **required_files, **model_dirs)
    local = replace(
        settings,
        paths=paths,
        translation=replace(settings.translation, model_path=translation_model),
    )
    local.validate_local_assets(require_asr=True)

    (model_dirs["diarization_japanese_segmentation"] / "model.ready").unlink()
    with pytest.raises(FileNotFoundError, match="japanese"):
        local.validate_local_assets(require_asr=True)


def test_local_diarization_config_replaces_all_hub_model_references(
    tmp_path: Path,
) -> None:
    pipeline = tmp_path / "pipeline"
    pipeline.mkdir()
    (pipeline / "config.yaml").write_text(
        "pipeline:\n"
        "  params:\n"
        "    segmentation: pyannote/segmentation-3.0\n"
        "    embedding: pyannote/wespeaker-voxceleb-resnet34-LM\n",
        encoding="utf-8",
    )
    segmentation = tmp_path / "segmentation"
    embedding = tmp_path / "embedding"
    segmentation.mkdir()
    embedding.mkdir()
    segmentation_checkpoint = segmentation / "pytorch_model.bin"
    embedding_checkpoint = embedding / "pytorch_model.bin"
    segmentation_checkpoint.write_bytes(b"segmentation")
    embedding_checkpoint.write_bytes(b"embedding")

    output = KotobaDiarizedTransformersBackend._write_local_diarization_config(
        pipeline, segmentation, embedding, tmp_path / "cache"
    )
    text = output.read_text(encoding="utf-8")

    local_embedding = output.parent / "speaker-embedding.bin"
    assert str(segmentation_checkpoint.resolve()) in text
    assert str(local_embedding.resolve()) in text
    assert local_embedding.read_bytes() == embedding_checkpoint.read_bytes()
    assert "pyannote/segmentation-3.0" not in text
