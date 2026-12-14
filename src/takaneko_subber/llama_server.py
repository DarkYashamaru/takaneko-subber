from __future__ import annotations

from contextlib import AbstractContextManager
import json
from pathlib import Path
import subprocess
import time
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from .settings import TranslationSettings


class LlamaServer(AbstractContextManager["LlamaServer"]):
    def __init__(
        self,
        executable: Path,
        settings: TranslationSettings,
        work_dir: Path,
        startup_timeout: float = 120.0,
    ) -> None:
        self.executable = executable
        self.settings = settings
        self.work_dir = work_dir
        self.startup_timeout = startup_timeout
        self.process: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None

    @property
    def base_url(self) -> str:
        return f"http://{self.settings.host}:{self.settings.port}"

    def command(self) -> list[str]:
        return [
            str(self.executable),
            "--model",
            str(self.settings.model_path),
            "--host",
            self.settings.host,
            "--port",
            str(self.settings.port),
            "--ctx-size",
            str(self.settings.context_size),
            "--n-gpu-layers",
            self.settings.gpu_layers,
            "--fit",
            "off" if not self.settings.fit else "on",
            "--flash-attn",
            "on" if self.settings.flash_attention else "off",
            "--cache-type-k",
            self.settings.cache_type_k,
            "--cache-type-v",
            self.settings.cache_type_v,
            "--parallel",
            str(self.settings.parallel_slots),
            "--offline",
            "--no-webui",
            "--cors-origins",
            "localhost",
        ]

    def __enter__(self) -> "LlamaServer":
        if not self.executable.is_file():
            raise FileNotFoundError(f"llama-server is missing: {self.executable}")
        if not self.settings.model_path.is_file():
            raise FileNotFoundError(
                f"translation model is missing: {self.settings.model_path}"
            )

        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._log_file = (self.work_dir / "llama-server.log").open("ab")
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.process = subprocess.Popen(
            self.command(),
            cwd=self.executable.parent,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
        self._wait_until_ready()
        return self

    def __exit__(self, *args: object) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self._log_file:
            self._log_file.close()

    def chat(self, messages: list[dict[str, str]]) -> str:
        schema = {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
        }
        payload = {
            "model": self.settings.model_path.name,
            "messages": messages,
            "temperature": self.settings.temperature,
            "top_p": self.settings.top_p,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "subtitle_translations",
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        response = self._request("/v1/chat/completions", payload)
        return str(response["choices"][0]["message"]["content"])

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.process and self.process.poll() is not None:
                raise RuntimeError(
                    "llama-server exited during startup; inspect .work/llama-server.log"
                )
            try:
                with urlopen(self.base_url + "/health", timeout=1) as response:
                    if response.status == 200:
                        return
            except (URLError, TimeoutError):
                time.sleep(0.5)
        raise TimeoutError("llama-server did not become ready before timeout")

    def _request(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(
            self.base_url + endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=600) as response:
            return json.loads(response.read().decode("utf-8"))
