from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
from typing import Callable, Sequence

from .contracts import Chunk
from .progress import ProgressCallback, no_progress
from .settings import AudioSettings, ChunkingSettings


CommandRunner = Callable[..., subprocess.CompletedProcess[str]]


class Preprocessor:
    def __init__(
        self,
        ffmpeg: str,
        ffprobe: str,
        work_dir: Path,
        audio: AudioSettings,
        chunking: ChunkingSettings,
        runner: CommandRunner = subprocess.run,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe
        self.work_dir = work_dir
        self.audio = audio
        self.chunking = chunking
        self.runner = runner
        self.progress = progress or no_progress

    def run(self, input_path: str | Path) -> list[Chunk]:
        source = Path(input_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"input media does not exist: {source}")

        job_dir = self.work_dir / source.stem
        chunk_dir = job_dir / "chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        wav_path = job_dir / "audio-16k-mono.wav"
        self.progress("Extracting 16 kHz mono audio with FFmpeg.")
        self._run(self.extraction_command(source, wav_path))

        duration = self.probe_duration(wav_path)
        self.progress(
            f"Extracted audio duration: {duration:.1f}s. Analyzing silence boundaries."
        )
        silences = self.detect_silence_points(wav_path)
        boundaries = self.choose_boundaries(duration, silences)

        chunks: list[Chunk] = []
        ranges = list(zip(boundaries, boundaries[1:]))
        for index, (start, end) in enumerate(ranges, 1):
            self.progress(
                f"Writing audio chunk {index}/{len(ranges)} "
                f"({start:.1f}s-{end:.1f}s)."
            )
            chunk_path = chunk_dir / f"chunk-{index:04d}.wav"
            self._run(self.chunk_command(wav_path, chunk_path, start, end - start))
            chunks.append(Chunk(chunk_path, t_offset=start, duration=end - start))
        self.progress(f"Preprocessing complete: {len(chunks)} audio chunk(s).")
        return chunks

    def extraction_command(self, source: Path, output: Path) -> list[str]:
        return [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-vn",
            "-ac",
            str(self.audio.channels),
            "-ar",
            str(self.audio.sample_rate),
            "-c:a",
            "pcm_s16le",
            str(output),
        ]

    def chunk_command(
        self, source: Path, output: Path, start: float, duration: float
    ) -> list[str]:
        return [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(source),
            "-t",
            f"{duration:.3f}",
            "-ac",
            str(self.audio.channels),
            "-ar",
            str(self.audio.sample_rate),
            "-c:a",
            "pcm_s16le",
            str(output),
        ]

    def probe_duration(self, path: Path) -> float:
        result = self._run(
            [
                self.ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
        )
        duration = float(json.loads(result.stdout)["format"]["duration"])
        if duration <= 0:
            raise ValueError("input audio has no positive duration")
        return duration

    def detect_silence_points(self, path: Path) -> list[float]:
        result = self._run(
            [
                self.ffmpeg,
                "-hide_banner",
                "-nostats",
                "-i",
                str(path),
                "-af",
                (
                    f"silencedetect=noise={self.chunking.silence_db}dB:"
                    f"d={self.chunking.silence_min_duration}"
                ),
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
        )
        starts = [
            float(value)
            for value in re.findall(r"silence_start:\s*([0-9.]+)", result.stderr)
        ]
        ends = [
            float(value)
            for value in re.findall(r"silence_end:\s*([0-9.]+)", result.stderr)
        ]
        return [(start + end) / 2 for start, end in zip(starts, ends)]

    def choose_boundaries(
        self, duration: float, silence_points: Sequence[float]
    ) -> list[float]:
        target = self.chunking.target_duration_seconds
        window = self.chunking.silence_search_window_seconds
        boundaries = [0.0]
        while duration - boundaries[-1] > target:
            desired = boundaries[-1] + target
            candidates = [
                point
                for point in silence_points
                if boundaries[-1] < point < duration
                and abs(point - desired) <= window
            ]
            boundary = min(candidates, key=lambda point: abs(point - desired)) if candidates else desired
            boundaries.append(round(boundary, 3))
        boundaries.append(round(duration, 3))
        return boundaries

    def _run(
        self, command: list[str], *, capture_output: bool = False
    ) -> subprocess.CompletedProcess[str]:
        return self.runner(
            command,
            check=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=capture_output,
        )
