from pathlib import Path
import subprocess

from takaneko_subber.preprocess import Preprocessor
from takaneko_subber.settings import AudioSettings, ChunkingSettings


def make_preprocessor(tmp_path: Path, runner, progress=None) -> Preprocessor:
    return Preprocessor(
        "ffmpeg",
        "ffprobe",
        tmp_path / "work",
        AudioSettings(sample_rate=16000, channels=1),
        ChunkingSettings(600, -35, 0.5, 60),
        runner=runner,
        progress=progress,
    )


def test_preprocess_builds_16k_mono_command_and_silence_chunks(tmp_path: Path) -> None:
    source = tmp_path / "input.mp4"
    source.touch()
    commands: list[list[str]] = []

    def runner(command, **kwargs):
        commands.append(command)
        if command[0] == "ffprobe":
            return subprocess.CompletedProcess(command, 0, '{"format":{"duration":"1250"}}', "")
        if "silencedetect" in " ".join(command):
            stderr = "silence_start: 588\nsilence_end: 592\nsilence_start: 1198\nsilence_end: 1202"
            return subprocess.CompletedProcess(command, 0, "", stderr)
        return subprocess.CompletedProcess(command, 0, "", "")

    chunks = make_preprocessor(tmp_path, runner).run(source)

    extraction = commands[0]
    assert extraction[extraction.index("-ar") + 1] == "16000"
    assert extraction[extraction.index("-ac") + 1] == "1"
    assert extraction[-1].endswith("audio-16k-mono.wav")
    assert [chunk.t_offset for chunk in chunks] == [0.0, 590.0, 1200.0]
    assert chunks[-1].duration == 50.0
    assert all(chunk.path.suffix == ".wav" for chunk in chunks)


def test_preprocess_uses_hard_cuts_without_nearby_silence(tmp_path: Path) -> None:
    preprocessor = make_preprocessor(tmp_path, lambda *args, **kwargs: None)

    assert preprocessor.choose_boundaries(1250, []) == [0.0, 600.0, 1200.0, 1250]
    assert preprocessor.choose_boundaries(40, []) == [0.0, 40]


def test_preprocess_reports_extraction_analysis_and_chunk_progress(
    tmp_path: Path,
) -> None:
    source = tmp_path / "input.mp4"
    source.touch()
    messages: list[str] = []

    def runner(command, **kwargs):
        if command[0] == "ffprobe":
            return subprocess.CompletedProcess(
                command, 0, '{"format":{"duration":"40"}}', ""
            )
        return subprocess.CompletedProcess(command, 0, "", "")

    make_preprocessor(tmp_path, runner, messages.append).run(source)

    assert any("Extracting 16 kHz" in message for message in messages)
    assert any("Analyzing silence" in message for message in messages)
    assert any("audio chunk 1/1" in message for message in messages)
    assert messages[-1] == "Preprocessing complete: 1 audio chunk(s)."
