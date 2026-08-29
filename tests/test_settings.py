from takaneko_subber.settings import load_settings


def test_local_configuration_resolves_and_validates() -> None:
    settings = load_settings("config.toml")

    settings.validate_local_assets()
    assert settings.transcription.language == "ja"
    assert settings.transcription.device == "cuda"
    assert settings.translation.gpu_layers == "all"
    assert settings.translation.fit is False
    assert settings.translation.context_size == 4096
    assert settings.translation.model_path.name == (
        "qwen2.5-7b-instruct-q4_k_m.gguf"
    )

