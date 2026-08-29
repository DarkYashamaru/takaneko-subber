from takaneko_subber.idol_context import load_idol_context


def test_context_builds_canonical_translation_hints() -> None:
    context = load_idol_context("takaneko_stt_context.yaml")
    hints = dict(context.translation_hints)

    assert context.group_name == "高嶺のなでしこ"
    assert hints["高嶺のなでしこ"] == "Takane no Nadeshiko"
    assert hints["籾山ひめり"] == "Momiyama Himeri"
    assert hints["たかねこ"] == "Takane no Nadeshiko"
    assert len(context.raw["members"]) == 9

