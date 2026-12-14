from pathlib import Path

import pytest
import srt

from takaneko_subber.contracts import Segment, TranslatedSegment
from takaneko_subber.subtitle import SubtitleWriter


def test_writer_creates_utf8_valid_srt_with_continuous_indices(tmp_path: Path) -> None:
    segments = [
        TranslatedSegment(1.234, 2.5, "高嶺のなでしこです", "We are Takane no Nadeshiko."),
        TranslatedSegment(3, 4.125, "よろしくね", "Nice to meet you!"),
    ]
    path = SubtitleWriter().write(segments, tmp_path / "output.srt")

    text = path.read_text(encoding="utf-8")
    parsed = list(srt.parse(text))
    assert [item.index for item in parsed] == [1, 2]
    assert "00:00:01,234 --> 00:00:02,500" in text
    assert parsed[0].content == "We are Takane no Nadeshiko."


def test_writer_rejects_non_chronological_input() -> None:
    segments = [
        TranslatedSegment(3, 4, "後", "Later"),
        TranslatedSegment(1, 2, "前", "Earlier"),
    ]

    with pytest.raises(ValueError, match="chronological"):
        SubtitleWriter().serialize(segments)


def test_writer_preserves_overlapping_speakers_as_dialogue_cues(tmp_path: Path) -> None:
    segments = [
        TranslatedSegment(1, 4, "そうだね", "That's right.", "SPEAKER_00"),
        TranslatedSegment(2, 3, "かわいい", "So cute!", "SPEAKER_01"),
    ]

    path = SubtitleWriter().write(segments, tmp_path / "dialogue.srt")
    parsed = list(srt.parse(path.read_text(encoding="utf-8")))

    assert len(parsed) == 2
    assert [item.content for item in parsed] == ["- That's right.", "- So cute!"]
    assert parsed[0].end > parsed[1].start


def test_writer_produces_japanese_review_srt_with_speakers(tmp_path: Path) -> None:
    segments = [
        Segment(1, 4, "そうだね", "SPEAKER_00"),
        Segment(2, 3, "かわいい", "SPEAKER_01"),
    ]

    path = SubtitleWriter().write_source(segments, tmp_path / "japanese.srt")
    parsed = list(srt.parse(path.read_text(encoding="utf-8")))

    assert [item.content for item in parsed] == ["- そうだね", "- かわいい"]
