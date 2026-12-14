import json
from pathlib import Path

from takaneko_subber.contracts import Chunk, Segment, TranslatedSegment
from takaneko_subber.idol_context import load_idol_context
from takaneko_subber.pipeline import LocalPipeline, Pipeline
from takaneko_subber.settings import load_settings
from takaneko_subber.subtitle import SubtitleWriter


class FakePreprocessor:
    def run(self, input_path):
        return [Chunk(Path("fixture.wav"), 0, 3)]


class FakeTranscriber:
    def transcribe(self, chunks, context):
        return [Segment(0.5, 2.75, "高嶺のなでしこです")]


class FakeTranslator:
    def translate(self, segments):
        return [
            TranslatedSegment(
                segment.start,
                segment.end,
                segment.text,
                "We are Takane no Nadeshiko.",
            )
            for segment in segments
        ]


def test_deterministic_pipeline_produces_known_good_srt(tmp_path: Path) -> None:
    pipeline = Pipeline(
        FakePreprocessor(),
        FakeTranscriber(),
        FakeTranslator(),
        SubtitleWriter(),
        load_idol_context("takaneko_stt_context.yaml"),
    )

    result = pipeline.run(tmp_path / "input.mp4", tmp_path / "output.srt")

    assert result.chunk_count == 1
    assert result.segment_count == 1
    assert result.output_path.read_text(encoding="utf-8") == (
        "1\n00:00:00,500 --> 00:00:02,750\nWe are Takane no Nadeshiko.\n\n"
    )


def test_japanese_sidecar_names_preserve_output_suffix_case(tmp_path: Path) -> None:
    output = tmp_path / "Episode.SRT"

    assert LocalPipeline._sidecar_path(output, "jp") == tmp_path / "Episode_jp.SRT"
    assert LocalPipeline._sidecar_path(output, "jp_raw") == (
        tmp_path / "Episode_jp_raw.SRT"
    )


def test_effective_transcription_settings_are_json_serializable() -> None:
    pipeline = LocalPipeline(load_settings("config.toml"))

    payload = pipeline._transcription_settings_payload(4)
    serialized = json.loads(json.dumps(payload))

    assert serialized["speaker_count"] == 4
    assert serialized["transcription"]["decoding_mode"] == "chunked"
    assert serialized["transcription"]["temperatures"] == [0.0]
