from dataclasses import replace
from pathlib import Path

import pytest

from takaneko_subber.contracts import Chunk, Segment
from takaneko_subber.idol_context import load_idol_context
from takaneko_subber.settings import load_settings
from takaneko_subber.transcribe import (
    JapaneseTranscriber,
    KotobaDiarizedTransformersBackend,
    KotobaQualityFirstBackend,
    KotobaTransformersBackend,
    LocalJapanesePunctuator,
    SpeakerTurn,
    build_asr_prompt,
)


class FakeBackend:
    def __init__(self, results, fail_batches=()):
        self.results = iter(results)
        self.fail_batches = set(fail_batches)
        self.batch_sizes: list[int] = []
        self.prompts: list[str] = []
        self.cache_clears = 0

    def transcribe(self, path, prompt, batch_size):
        self.batch_sizes.append(batch_size)
        self.prompts.append(prompt)
        if batch_size in self.fail_batches:
            raise RuntimeError("CUDA out of memory")
        return next(self.results)

    def clear_cuda_cache(self):
        self.cache_clears += 1


class FakePunctuator:
    def punctuate(self, texts):
        assert all(text.strip() for text in texts)
        return [text + "。" if text else text for text in texts]


def test_transcription_globalizes_timestamps_filters_blanks_and_uses_context() -> None:
    settings = replace(load_settings().transcription, prompt_enabled=True)
    backend = FakeBackend(
        [
            {
                "chunks": [
                    {"timestamp": (2.0, 3.5), "text": " 高嶺のなでしこです "},
                    {"timestamp": (4.0, 5.0), "text": "   "},
                ]
            }
        ]
    )
    context = load_idol_context("takaneko_stt_context.yaml")
    transcriber = JapaneseTranscriber(settings, backend, FakePunctuator())

    result = transcriber.transcribe([Chunk(Path("chunk.wav"), 600, 20)], context)

    assert result == [Segment(602.0, 603.5, "高嶺のなでしこです。")]
    assert backend.batch_sizes == [4]
    assert "籾山ひめり" in backend.prompts[0]
    assert len(backend.prompts[0]) <= settings.prompt_max_chars


def test_transcription_preserves_speaker_and_globalizes_overlapping_timestamps() -> None:
    settings = load_settings().transcription
    backend = FakeBackend(
        [
            {
                "chunks": [
                    {
                        "timestamp": (1.0, 3.0),
                        "text": "そうだね",
                        "speaker_id": "SPEAKER_00",
                    },
                    {
                        "timestamp": (2.0, 2.8),
                        "text": "かわいい",
                        "speaker_id": "SPEAKER_01",
                    },
                ]
            }
        ]
    )
    transcriber = JapaneseTranscriber(settings, backend)

    result = transcriber.transcribe(
        [Chunk(Path("chunk.wav"), 600, 20)],
        load_idol_context("takaneko_stt_context.yaml"),
    )

    assert result == [
        Segment(601.0, 603.0, "そうだね", "SPEAKER_00"),
        Segment(602.0, 602.8, "かわいい", "SPEAKER_01"),
    ]


def test_transcription_disables_context_prompt_by_default() -> None:
    settings = load_settings().transcription
    backend = FakeBackend([{"chunks": []}])
    transcriber = JapaneseTranscriber(settings, backend)

    transcriber.transcribe(
        [Chunk(Path("chunk.wav"), 0, 10)],
        load_idol_context("takaneko_stt_context.yaml"),
    )

    assert backend.prompts == [""]


def test_detailed_transcription_preserves_raw_and_records_implausible_rejection() -> None:
    settings = load_settings().transcription
    backend = FakeBackend(
        [
            {
                "chunks": [
                    {
                        "timestamp": (0.0, 0.05),
                        "text": "ごめん",
                        "speaker_id": "SPEAKER_00",
                    },
                    {
                        "timestamp": (1.0, 3.0),
                        "text": "たかねこ",
                        "speaker_id": "SPEAKER_01",
                    },
                ]
            }
        ]
    )
    transcriber = JapaneseTranscriber(settings, backend, FakePunctuator())

    result = transcriber.transcribe_detailed(
        [Chunk(Path("chunk.wav"), 10, 20)],
        load_idol_context("takaneko_stt_context.yaml"),
    )

    assert result.raw_segments == (
        Segment(10.0, 10.05, "ごめん", "SPEAKER_00"),
        Segment(11.0, 13.0, "たかねこ", "SPEAKER_01"),
    )
    assert result.segments == (
        Segment(11.0, 13.0, "たかねこ。", "SPEAKER_01"),
    )
    assert result.rejected_segments[0].segment.text == "ごめん"
    assert "implausible_text_rate" in result.rejected_segments[0].reason


def test_transcription_retries_smaller_batches_only_for_cuda_oom() -> None:
    settings = load_settings().transcription
    backend = FakeBackend([{"chunks": []}], fail_batches=(4, 2))
    messages: list[str] = []
    transcriber = JapaneseTranscriber(settings, backend, progress=messages.append)

    transcriber.transcribe(
        [Chunk(Path("chunk.wav"), 0, 10)],
        load_idol_context("takaneko_stt_context.yaml"),
    )

    assert backend.batch_sizes == [4, 2, 1]
    assert backend.cache_clears == 2
    assert any("audio chunk 1/1" in message for message in messages)
    assert any("batch size 4" in message and "batch size 2" in message for message in messages)
    assert any("batch size 2" in message and "batch size 1" in message for message in messages)


def test_overlong_segment_splits_at_punctuation_with_continuous_timing() -> None:
    settings = load_settings().transcription
    transcriber = JapaneseTranscriber(settings, FakeBackend([]))
    source = Segment(
        10,
        28,
        "今日はみんなで遊びます。とても楽しみにしていました。よろしくお願いします。",
        "SPEAKER_02",
    )

    parts = transcriber._split_overlong(source)

    assert len(parts) == 3
    assert "".join(part.text for part in parts) == source.text
    assert parts[0].start == source.start
    assert parts[-1].end == source.end
    assert all(part.speaker_id == "SPEAKER_02" for part in parts)
    assert all(current.end == following.start for current, following in zip(parts, parts[1:]))


def test_punctuation_validation_preserves_existing_or_invalid_text() -> None:
    assert LocalJapanesePunctuator.validate("楽しい？", "楽しい。") == "楽しい？"
    assert LocalJapanesePunctuator.validate("たかねこ", "<unk>") == "たかねこ"
    assert LocalJapanesePunctuator.validate("たかねこ", "たかねこ。") == "たかねこ。"


def test_punctuation_inference_failure_preserves_raw_text() -> None:
    class BrokenModel:
        def infer(self, texts):
            raise RuntimeError("ONNX failure")

    punctuator = LocalJapanesePunctuator.__new__(LocalJapanesePunctuator)
    punctuator._model = BrokenModel()

    assert punctuator.punctuate(["たかねこ"]) == ["たかねこ"]


def test_asr_prompt_prioritizes_names_before_song_titles() -> None:
    context = load_idol_context("takaneko_stt_context.yaml")
    prompt = build_asr_prompt(context, max_chars=120)

    assert prompt.startswith("高嶺のなでしこ")
    assert "城月菜央" in prompt
    assert "籾山ひめり" in prompt
    assert len(prompt) <= 120


def test_kotoba_audio_shape_workaround_adds_batch_dimension() -> None:
    import numpy as np

    outputs = [{"audio_array": np.zeros(16000, dtype=np.float32)}]
    KotobaTransformersBackend._ensure_batched_audio(outputs)

    assert outputs[0]["audio_array"].shape == (1, 16000)


def test_v22_postprocessor_uses_both_local_timestamp_boundaries() -> None:
    class FakeTokenizer:
        def _decode_asr(self, outputs, **kwargs):
            return "はい", {"chunks": [{"timestamp": (0.5, 2.0), "text": "はい"}]}

    class FakeFeatureExtractor:
        chunk_length = 30

    class FakeModel:
        class config:
            max_source_positions = 1500

    result = KotobaDiarizedTransformersBackend.decode_speaker_outputs(
        [{"speaker_span": (10.0, 15.0), "speaker_id": "SPEAKER_01"}],
        tokenizer=FakeTokenizer(),
        feature_extractor=FakeFeatureExtractor(),
        model=FakeModel(),
        silence_padding_seconds=0.5,
    )

    assert result["chunks"] == [
        {
            "timestamp": (10.0, 11.5),
            "speaker_id": "SPEAKER_01",
            "text": "はい",
        }
    ]


def test_v22_backend_forwards_known_speaker_count() -> None:
    class FakePipeline:
        def __init__(self):
            self.options = None

        def __call__(self, path, **options):
            self.options = options
            return {"chunks": []}

    backend = KotobaDiarizedTransformersBackend.__new__(
        KotobaDiarizedTransformersBackend
    )
    backend._settings = load_settings().transcription
    backend._speaker_count = 4
    backend._device = "cuda:0"
    backend._pipeline = FakePipeline()

    backend.transcribe(Path("fixture.wav"), "", batch_size=2)

    assert backend._pipeline.options["num_speakers"] == 4
    assert backend._pipeline.options["add_silence_start"] == 0.5
    assert backend._pipeline.options["chunk_length_s"] == 15


def test_quality_backend_assigns_speaker_by_overlap_and_refines_to_speech() -> None:
    result = KotobaQualityFirstBackend.assign_speakers(
        [{"timestamp": (0.0, 10.0), "text": "会話"}],
        [
            SpeakerTurn(1.0, 3.0, "SPEAKER_01"),
            SpeakerTurn(3.0, 8.0, "SPEAKER_02"),
        ],
    )

    assert result == [
        {
            "timestamp": (1.0, 8.0),
            "text": "会話",
            "speaker_id": "SPEAKER_02",
        }
    ]


def test_quality_backend_resolves_speaker_ties_and_missing_overlap() -> None:
    result = KotobaQualityFirstBackend.assign_speakers(
        [
            {"timestamp": (0.0, 4.0), "text": "同時"},
            {"timestamp": (5.0, 6.0), "text": "不明"},
        ],
        [
            SpeakerTurn(0.0, 2.0, "SPEAKER_01"),
            SpeakerTurn(2.0, 4.0, "SPEAKER_00"),
        ],
    )

    assert result[0]["speaker_id"] == "SPEAKER_00"
    assert result[0]["timestamp"] == (0.0, 4.0)
    assert result[1]["speaker_id"] is None
    assert result[1]["timestamp"] == (5.0, 6.0)


def test_quality_backend_recovers_missing_end_from_next_asr_segment() -> None:
    result = KotobaQualityFirstBackend.assign_speakers(
        [
            {"timestamp": (1.0, None), "text": "途中まで"},
            {"timestamp": (3.0, 4.0), "text": "次です"},
        ],
        [],
        audio_duration=10.0,
    )

    assert result[0]["timestamp"] == (1.0, 3.0)
    assert result[0]["_timestamp_end_inferred"] is True
    assert "_timestamp_end_inferred" not in result[1]


def test_quality_backend_recovers_final_end_from_diarization_or_audio() -> None:
    diarized = KotobaQualityFirstBackend.assign_speakers(
        [{"timestamp": (8.0, None), "text": "最後です"}],
        [SpeakerTurn(8.2, 9.5, "SPEAKER_00")],
        audio_duration=10.0,
    )
    audio_bounded = KotobaQualityFirstBackend.assign_speakers(
        [{"timestamp": (8.0, None), "text": "最後です"}],
        [],
        audio_duration=10.0,
    )

    assert diarized[0]["timestamp"] == (8.2, 9.5)
    assert diarized[0]["speaker_id"] == "SPEAKER_00"
    assert audio_bounded[0]["timestamp"] == (8.0, 10.0)


def test_quality_backend_rejects_missing_start_timestamp() -> None:
    with pytest.raises(ValueError, match="without a start"):
        KotobaQualityFirstBackend.assign_speakers(
            [{"timestamp": (None, 2.0), "text": "位置不明"}],
            [],
            audio_duration=3.0,
        )


def test_quality_backend_forwards_continuous_asr_and_speaker_options() -> None:
    class FakePipeline:
        def __init__(self):
            self.options = None

        def __call__(self, path, **options):
            self.options = options
            return {"chunks": [{"timestamp": (0.0, 2.0), "text": "はい"}]}

    backend = KotobaQualityFirstBackend.__new__(KotobaQualityFirstBackend)
    settings = load_settings().transcription
    backend._settings = settings
    backend._speaker_count = 4
    backend._device = "cuda:0"
    backend._asr_pipeline = FakePipeline()
    backend._diarize = lambda path: [SpeakerTurn(0.0, 2.0, "SPEAKER_00")]

    result = backend.transcribe(Path("fixture.wav"), "", batch_size=2)

    assert backend._asr_pipeline.options["chunk_length_s"] == (
        settings.chunk_length_seconds
    )
    assert backend._asr_pipeline.options["stride_length_s"] == (
        settings.stride_length_seconds
    )
    assert backend._asr_pipeline.options["batch_size"] == 2
    assert backend._asr_pipeline.options["return_timestamps"] is True
    generate = backend._asr_pipeline.options["generate_kwargs"]
    assert generate["num_beams"] == settings.num_beams
    assert generate["temperature"] == settings.temperatures[0]
    assert "condition_on_prev_tokens" not in generate
    assert "compression_ratio_threshold" not in generate
    assert "logprob_threshold" not in generate
    assert "no_speech_threshold" not in generate
    assert backend._diarization_options() == {"num_speakers": 4}
    assert result["chunks"][0]["speaker_id"] == "SPEAKER_00"

    backend._speaker_count = None
    assert backend._diarization_options() == {}


def test_quality_backend_sequential_mode_omits_internal_chunking() -> None:
    class FakePipeline:
        def __init__(self):
            self.options = None

        def __call__(self, path, **options):
            self.options = options
            return {"chunks": [{"timestamp": (0.0, 2.0), "text": "はい"}]}

    backend = KotobaQualityFirstBackend.__new__(KotobaQualityFirstBackend)
    backend._settings = replace(
        load_settings().transcription,
        decoding_mode="sequential",
        condition_on_prev_tokens=True,
        num_beams=1,
        temperatures=(0.0, 0.2, 0.4, 0.6),
    )
    backend._speaker_count = None
    backend._device = "cuda:0"
    backend._asr_pipeline = FakePipeline()
    backend._diarize = lambda path: []

    backend.transcribe(Path("fixture.wav"), "", batch_size=1)

    options = backend._asr_pipeline.options
    assert "chunk_length_s" not in options
    assert "stride_length_s" not in options
    assert options["batch_size"] == 1
    assert options["generate_kwargs"]["condition_on_prev_tokens"] is True
    assert options["generate_kwargs"]["temperature"] == (0.0, 0.2, 0.4, 0.6)
    assert options["generate_kwargs"]["compression_ratio_threshold"] == 1.35
    assert options["generate_kwargs"]["logprob_threshold"] == -1.0
    assert options["generate_kwargs"]["no_speech_threshold"] == 0.6


def test_deduplication_only_removes_same_speaker_near_duplicates() -> None:
    segments = [
        Segment(1.0, 3.0, "かわいい", "SPEAKER_00"),
        Segment(1.1, 3.0, "かわいい。", "SPEAKER_00"),
        Segment(1.2, 2.5, "かわいい", "SPEAKER_01"),
    ]

    result = JapaneseTranscriber._deduplicate_same_speaker(segments)

    assert len(result) == 2
    assert {item.speaker_id for item in result} == {"SPEAKER_00", "SPEAKER_01"}
