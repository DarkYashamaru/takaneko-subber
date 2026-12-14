import os
from pathlib import Path
import subprocess

import pytest

from takaneko_subber.settings import load_settings
from takaneko_subber.transcribe import KotobaQualityFirstBackend


@pytest.mark.hardware
@pytest.mark.skipif(
    os.environ.get("RUN_HARDWARE_SMOKE") != "1",
    reason="set RUN_HARDWARE_SMOKE=1 to load the local CUDA ASR model",
)
def test_kotoba_runs_a_short_fixture_on_cuda(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    settings = load_settings()
    settings.validate_local_assets(require_asr=True)
    media = next(Path.cwd().glob("*.mp4"), None)
    if media is None:
        pytest.skip("no ignored MP4 fixture is present")

    fixture = tmp_path / "hardware-smoke.wav"
    subprocess.run(
        [
            settings.paths.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            "0",
            "-i",
            str(media),
            "-t",
            "30",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(fixture),
        ],
        check=True,
    )

    backend = KotobaQualityFirstBackend(
        settings.paths.asr_model,
        settings.transcription,
        settings.paths.diarization_pipeline,
        settings.paths.diarization_segmentation,
        settings.paths.diarization_embedding,
        settings.paths.diarization_japanese_segmentation,
        settings.paths.work_dir / "hardware-huggingface-v2.2",
        speaker_count=4,
    )
    result = backend.transcribe(fixture, "", batch_size=1)

    assert torch.cuda.is_available()
    assert torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 3060 Ti"
    assert result["chunks"]
    assert any(item["speaker_id"] for item in result["chunks"])
    assert all(item["timestamp"][1] > item["timestamp"][0] for item in result["chunks"])
