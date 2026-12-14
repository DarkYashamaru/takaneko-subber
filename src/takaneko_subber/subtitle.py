from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Sequence

import srt

from .contracts import Segment, TranslatedSegment


class SubtitleWriter:
    def __init__(self, encoding: str = "utf-8") -> None:
        self.encoding = encoding

    def write(
        self, segments: Sequence[TranslatedSegment], output_path: str | Path
    ) -> Path:
        subtitles = self.serialize(segments)
        path = Path(output_path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(subtitles, encoding=self.encoding, newline="\n")
        self.validate(path, expected_count=len(segments))
        return path

    def serialize(self, segments: Sequence[TranslatedSegment]) -> str:
        items: list[srt.Subtitle] = []
        if any(
            current.start < previous.start
            for previous, current in zip(segments, segments[1:])
        ):
            raise ValueError("subtitle segments are not chronological")
        dialogue_indices = _overlapping_speaker_indices(segments)
        for index, segment in enumerate(segments, 1):
            if not segment.translated_text.strip():
                raise ValueError("subtitle body must not be blank")
            content = segment.translated_text.strip()
            if index - 1 in dialogue_indices:
                content = "- " + content
            items.append(
                srt.Subtitle(
                    index=index,
                    start=timedelta(seconds=segment.start),
                    end=timedelta(seconds=segment.end),
                    content=content,
                )
            )
        return srt.compose(items, reindex=False, strict=True)

    def write_source(
        self, segments: Sequence[Segment], output_path: str | Path
    ) -> Path:
        if any(
            current.start < previous.start
            for previous, current in zip(segments, segments[1:])
        ):
            raise ValueError("subtitle segments are not chronological")
        dialogue_indices = _overlapping_speaker_indices(segments)
        items = [
            srt.Subtitle(
                index=index,
                start=timedelta(seconds=segment.start),
                end=timedelta(seconds=segment.end),
                content=("- " if index - 1 in dialogue_indices else "")
                + segment.text.strip(),
            )
            for index, segment in enumerate(segments, 1)
        ]
        path = Path(output_path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            srt.compose(items, reindex=False, strict=True),
            encoding=self.encoding,
            newline="\n",
        )
        self.validate(path, expected_count=len(segments))
        return path

    def validate(self, path: Path, expected_count: int) -> None:
        text = path.read_text(encoding=self.encoding)
        subtitles = list(srt.parse(text))
        if len(subtitles) != expected_count:
            raise ValueError("serialized subtitle count changed")
        for expected_index, subtitle in enumerate(subtitles, 1):
            if subtitle.index != expected_index:
                raise ValueError("subtitle indices are not continuous")
            if subtitle.end <= subtitle.start:
                raise ValueError("subtitle timestamp ordering is invalid")
            if not subtitle.content.strip():
                raise ValueError("subtitle body must not be blank")


def _overlapping_speaker_indices(
    segments: Sequence[Segment] | Sequence[TranslatedSegment],
) -> set[int]:
    indices: set[int] = set()
    for left_index, left in enumerate(segments):
        if not left.speaker_id:
            continue
        for right_index in range(left_index + 1, len(segments)):
            right = segments[right_index]
            if right.start >= left.end:
                break
            if (
                right.speaker_id
                and right.speaker_id != left.speaker_id
                and right.end > left.start
            ):
                indices.update((left_index, right_index))
    return indices
