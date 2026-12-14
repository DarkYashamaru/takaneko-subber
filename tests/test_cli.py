from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

import pytest

from takaneko_subber.cli import _parse_speaker_count, _resolve_output_path, app
import takaneko_subber.cli as cli_module


def test_cli_exposes_translate_command() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "translate" in result.stdout


def test_cli_parses_automatic_and_known_speaker_counts() -> None:
    assert _parse_speaker_count("auto") is None
    assert _parse_speaker_count("4") == 4
    with pytest.raises(ValueError, match="positive integer"):
        _parse_speaker_count("0")


@pytest.mark.parametrize(
    "filename",
    [
        "【高嶺のなでしこ】番組.MP4",
        "episode.part.01.mkv",
        "idol-interview.wav",
    ],
)
def test_default_output_replaces_only_the_final_input_suffix(
    tmp_path: Path, filename: str
) -> None:
    input_path = tmp_path / filename

    assert _resolve_output_path(input_path, None) == input_path.with_suffix(".srt")


def test_explicit_output_wins_and_output_must_not_replace_input(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "episode.mp4"
    explicit = tmp_path / "custom-name.srt"

    assert _resolve_output_path(input_path, explicit) == explicit
    with pytest.raises(ValueError, match="different from the input"):
        _resolve_output_path(input_path, input_path)
    with pytest.raises(ValueError, match="different from the input"):
        _resolve_output_path(tmp_path / "already.srt", None)


def test_translate_loads_root_config_by_default_and_accepts_alternate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[Path] = []
    outputs: list[Path] = []

    def fake_load_settings(path):
        loaded.append(path)
        return object()

    class FakeLocalPipeline:
        def __init__(self, settings, progress=None):
            self.progress = progress

        def run(self, input_path, output_path, speaker_count):
            outputs.append(output_path)
            if self.progress:
                self.progress("Fake pipeline stage complete.")
            return SimpleNamespace(
                segment_count=0,
                output_path=output_path,
                chunk_count=0,
                review_path=None,
                source_subtitle_path=None,
                raw_source_subtitle_path=None,
            )

    monkeypatch.setattr(cli_module, "load_settings", fake_load_settings)
    monkeypatch.setattr(cli_module, "LocalPipeline", FakeLocalPipeline)
    input_path = tmp_path / "fixture.wav"
    input_path.write_bytes(b"fixture")
    output_path = tmp_path / "output.srt"
    runner = CliRunner()

    default_result = runner.invoke(
        app,
        ["translate", "--input", str(input_path)],
    )
    alternate = tmp_path / "alternate.toml"
    alternate_result = runner.invoke(
        app,
        [
            "translate",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--config",
            str(alternate),
        ],
    )

    assert default_result.exit_code == 0
    assert alternate_result.exit_code == 0
    assert loaded == [Path("config.toml"), alternate]
    assert outputs == [input_path.with_suffix(".srt"), output_path]
    assert "Fake pipeline stage complete." in default_result.stderr
    assert "[00:00:" in default_result.stderr
