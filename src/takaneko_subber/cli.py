from __future__ import annotations

from pathlib import Path
import os
import sys
import time

import typer

from .pipeline import LocalPipeline
from .progress import ProgressCallback
from .settings import load_settings


app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main() -> None:
    """Local Japanese idol subtitle tools."""


@app.command()
def translate(
    input_path: Path = typer.Option(
        ..., "--input", exists=True, file_okay=True, dir_okay=False
    ),
    output_path: Path | None = typer.Option(None, "--output", dir_okay=False),
    config: Path = typer.Option(Path("config.toml"), "--config"),
    speakers: str = typer.Option(
        "auto",
        "--speakers",
        help="Known speaker count, or 'auto' for Kotoba diarization.",
    ),
) -> None:
    """Translate one Japanese media file into an English SRT file."""
    started = time.monotonic()
    progress = _progress_reporter(started)
    try:
        resolved_output = _resolve_output_path(input_path, output_path)
        speaker_count = _parse_speaker_count(speakers)
        progress(f"Input: {input_path.resolve()}")
        progress(f"Output: {resolved_output.resolve()}")
        progress(f"Configuration: {config.resolve()}")
        progress(
            "Speaker count: "
            + (str(speaker_count) if speaker_count is not None else "automatic")
        )
        result = LocalPipeline(load_settings(config), progress=progress).run(
            input_path, resolved_output, speaker_count
        )
    except Exception as error:
        typer.secho(f"Pipeline failed: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    elapsed = time.monotonic() - started
    typer.echo(
        f"Wrote {result.segment_count} subtitles to {result.output_path} "
        f"in {elapsed:.1f}s ({result.chunk_count} audio chunks)."
    )
    if result.review_path:
        typer.echo(f"Review data: {result.review_path}")
    if result.source_subtitle_path:
        typer.echo(f"Japanese SRT (Qwen input): {result.source_subtitle_path}")
    if result.raw_source_subtitle_path:
        typer.echo(f"Raw Japanese SRT: {result.raw_source_subtitle_path}")


def _parse_speaker_count(value: str) -> int | None:
    if value.casefold() == "auto":
        return None
    try:
        count = int(value)
    except ValueError as error:
        raise ValueError("--speakers must be 'auto' or a positive integer") from error
    if count < 1:
        raise ValueError("--speakers must be 'auto' or a positive integer")
    return count


def _resolve_output_path(input_path: Path, output_path: Path | None) -> Path:
    source = input_path.resolve()
    output = output_path if output_path is not None else source.with_suffix(".srt")
    if os.path.normcase(str(output.resolve())) == os.path.normcase(str(source)):
        raise ValueError("output path must be different from the input path")
    return output


def _progress_reporter(started: float) -> ProgressCallback:
    def report(message: str) -> None:
        elapsed = max(0, round(time.monotonic() - started))
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        typer.echo(
            f"[{hours:02d}:{minutes:02d}:{seconds:02d}] {message}",
            err=True,
        )
        sys.stderr.flush()

    return report
