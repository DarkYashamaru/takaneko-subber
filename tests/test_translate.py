import json

from takaneko_subber.contracts import Segment
from takaneko_subber.idol_context import load_idol_context
from takaneko_subber.settings import load_settings
from takaneko_subber.translate import LocalTranslator


class FakeChat:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = []

    def chat(self, messages):
        self.messages.append(messages)
        return next(self.responses)


def make_translator(responses, progress=None):
    return LocalTranslator(
        load_settings().translation,
        load_idol_context("takaneko_stt_context.yaml"),
        FakeChat(responses),
        progress=progress,
    )


def test_translation_preserves_mapping_metadata_and_idol_terms() -> None:
    segments = [
        Segment(1, 2, "高嶺のなでしこの籾山ひめりです", "SPEAKER_00"),
        Segment(3, 4, "今日も推しメンを応援してね"),
    ]
    translator = make_translator(
        [json.dumps(["I'm Momiyama Himeri from Takane no Nadeshiko.", "Cheer for your oshi today too!"])]
    )

    output = translator.translate(segments)

    assert len(output) == len(segments)
    assert output[0].start == segments[0].start
    assert output[0].source_text == segments[0].text
    assert output[0].speaker_id == "SPEAKER_00"
    assert "Takane no Nadeshiko" in output[0].translated_text
    assert "籾山ひめり => Momiyama Himeri" in translator.backend.messages[0][0]["content"]
    assert "SPEAKER_00" not in translator.backend.messages[0][1]["content"]
    assert "HoneyWorks" not in translator.backend.messages[0][0]["content"]


def test_translation_retries_then_falls_back_line_by_line() -> None:
    segments = [Segment(0, 1, "一つ"), Segment(1, 2, "二つ")]
    messages: list[str] = []
    translator = make_translator(
        ["not json", '["wrong count"]', '["One"]', '["Two"]'],
        progress=messages.append,
    )

    output = translator.translate(segments)

    assert [item.translated_text for item in output] == ["One", "Two"]
    assert len(translator.backend.messages) == 4
    assert "This is a retry" in translator.backend.messages[1][0]["content"]
    assert messages[0].startswith("Translating batch 1/1")
    assert any("retrying with the strict prompt" in message for message in messages)
    assert any("falling back to 2 line-by-line" in message for message in messages)
    assert sum("Line-by-line fallback" in message for message in messages) == 2
    assert messages[-1] == "Translation batch 1/1 complete."


def test_translation_retries_missing_terminology() -> None:
    segment = Segment(0, 2, "たかねこです")
    translator = make_translator(
        [
            '["We are Takane Coke."]',
            '["We are Takane no Nadeshiko."]',
        ]
    )

    output = translator.translate([segment])

    assert output[0].translated_text == "We are Takane no Nadeshiko."
    assert len(translator.backend.messages) == 2
    assert "MUST contain the exact text: Takane no Nadeshiko" in (
        translator.backend.messages[0][0]["content"]
    )


def test_translation_rejects_ordinals_and_speaker_labels() -> None:
    translator = make_translator(
        [
            '["1. So cute!"]',
            '["SPEAKER_00: So cute!"]',
            '["So cute!"]',
        ]
    )

    output = translator.translate([Segment(0, 1, "かわいい", "SPEAKER_00")])

    assert output[0].translated_text == "So cute!"
    assert len(translator.backend.messages) == 3


def test_translation_preserves_numeric_only_cues_without_calling_qwen() -> None:
    messages: list[str] = []
    translator = make_translator([], progress=messages.append)

    output = translator.translate([Segment(949.01, 949.65, "18.", "SPEAKER_01")])

    assert output[0].translated_text == "18."
    assert output[0].source_text == "18."
    assert translator.backend.messages == []
    assert any("numeric/punctuation-only" in message for message in messages)


def test_translation_reinserts_passthrough_cues_inside_mixed_batch() -> None:
    translator = make_translator(['["So cute!"]'])
    segments = [
        Segment(0, 1, "かわいい"),
        Segment(1, 2, "18."),
    ]

    output = translator.translate(segments)

    assert [item.translated_text for item in output] == ["So cute!", "18."]
    assert "Translate these 1 Japanese subtitle lines" in (
        translator.backend.messages[0][1]["content"]
    )
