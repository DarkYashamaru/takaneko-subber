import os

import pytest

from takaneko_subber.contracts import Segment
from takaneko_subber.idol_context import load_idol_context
from takaneko_subber.llama_server import LlamaServer
from takaneko_subber.settings import load_settings
from takaneko_subber.translate import LocalTranslator


@pytest.mark.hardware
@pytest.mark.skipif(
    os.environ.get("RUN_TRANSLATION_SMOKE") != "1",
    reason="set RUN_TRANSLATION_SMOKE=1 to load the local Qwen GGUF",
)
def test_qwen_returns_schema_valid_idol_translation() -> None:
    settings = load_settings()
    context = load_idol_context(settings.paths.context)

    with LlamaServer(
        settings.paths.llama_server,
        settings.translation,
        settings.paths.work_dir,
    ) as server:
        output = LocalTranslator(settings.translation, context, server).translate(
            [Segment(0, 2, "高嶺のなでしこの籾山ひめりです")]
        )

    assert len(output) == 1
    assert output[0].source_text == "高嶺のなでしこの籾山ひめりです"
    assert output[0].translated_text
