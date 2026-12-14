from takaneko_subber.llama_server import LlamaServer
from takaneko_subber.settings import load_settings


def test_llama_server_command_forces_full_gpu_and_offline_mode(tmp_path) -> None:
    settings = load_settings()
    server = LlamaServer(
        settings.paths.llama_server, settings.translation, tmp_path
    )
    command = server.command()

    assert command[command.index("--n-gpu-layers") + 1] == "all"
    assert command[command.index("--fit") + 1] == "off"
    assert command[command.index("--ctx-size") + 1] == "4096"
    assert command[command.index("--cors-origins") + 1] == "localhost"
    assert "--offline" in command
