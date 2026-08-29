from pathlib import Path

import pytest

from takaneko_subber.contracts import Chunk, Segment, TranslatedSegment


def test_stage_contracts_preserve_expected_values() -> None:
    chunk = Chunk(Path("chunk.wav"), t_offset=600.0, duration=30.0)
    segment = Segment(start=601.25, end=603.5, text="高嶺のなでしこです")
    translated = TranslatedSegment(
        start=segment.start,
        end=segment.end,
        source_text=segment.text,
        translated_text="We are Takane no Nadeshiko.",
    )

    assert chunk.t_offset == 600.0
    assert translated.start == segment.start
    assert translated.end == segment.end
    assert translated.source_text == segment.text


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Chunk(Path("chunk.wav"), t_offset=-1, duration=1),
        lambda: Segment(start=2, end=1, text="日本語"),
        lambda: TranslatedSegment(0, 1, "日本語", "  "),
    ],
)
def test_stage_contracts_reject_invalid_values(factory) -> None:
    with pytest.raises(ValueError):
        factory()

