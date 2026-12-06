"""Clients VLM : Ollama local et API compatible OpenAI.

Le meme contrat est expose pour les deux backends :
``chat(image_path, system, user, schema) -> VLMResponse``.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests
from PIL import Image


@dataclass
class VLMResponse:
    content: str
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    backend: str = ""
    model: str = ""


def _b64(
    image_path: str | Path,
    max_width: int | None = None,
    min_width: int | None = None,
) -> str:
    """PNG en base64, redimensionne si necessaire.

    Les crops 300 dpi font ~2400 px de large ; Qwen2.5-VL genere alors trop de
    tokens d'image et peut saturer la memoire du runner.  1800 px garde les
    montants lisibles tout en divisant le nombre de patches.

    A l'inverse, un crop de **cellule** ne fait que ~150 px de large : le
    modele voit alors des chiffres minuscules.  ``min_width`` les agrandit
    (interpolation Lanczos) pour stabiliser la lecture.
    """
    with Image.open(image_path) as image:
        target = image.width
        if max_width and image.width > max_width:
            target = max_width
        elif min_width and image.width < min_width:
            target = min_width
        if target != image.width:
            height = round(image.height * target / image.width)
            resized = image.resize((target, height), Image.LANCZOS)
            buffer = io.BytesIO()
            resized.save(buffer, format="PNG", optimize=True)
            return base64.b64encode(buffer.getvalue()).decode("ascii")
    return base64.b64encode(Path(image_path).read_bytes()).decode("ascii")


class OllamaClient:
    def __init__(
        self,
        model: str = "qwen2.5vl:3b",
        host: str | None = None,
        timeout: int = 600,
        num_ctx: int = 8192,
        num_predict: int = 4096,
        max_image_width: int = 1800,
        min_image_width: int | None = None,
    ) -> None:
        self.model = model
        self.host = (host or os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.max_image_width = max_image_width
        self.min_image_width = min_image_width

    @property
    def backend(self) -> str:
        return "ollama"

    def health(self) -> dict:
        response = requests.get(f"{self.host}/api/tags", timeout=10)
        response.raise_for_status()
        return response.json()

    def chat(self, image_path, system: str, user: str, schema: dict | None = None) -> VLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user, "images": [_b64(image_path, self.max_image_width, self.min_image_width)]},
            ],
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0,
                "top_p": 0.1,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "repeat_penalty": 1.05,
            },
        }
        if schema is not None:
            payload["format"] = schema

        started = time.perf_counter()
        response = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        latency = time.perf_counter() - started
        response.raise_for_status()
        data = response.json()
        content = (data.get("message") or {}).get("content", "")
        return VLMResponse(
            content=content,
            latency_s=latency,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            raw=data,
            backend=self.backend,
            model=self.model,
        )


class OpenAICompatibleClient:
    """Client pour OpenAI / vLLM / LiteLLM / tout endpoint compatible."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: int = 300,
        json_schema: bool = True,
    ) -> None:
        self.model = model or os.getenv("VLM_MODEL", "gpt-4o")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or ""
        self.timeout = timeout
        self.json_schema = json_schema
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY absent : utilise --backend ollama ou definis la cle.")

    @property
    def backend(self) -> str:
        return "openai-compatible"

    def health(self) -> dict:
        response = requests.get(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    def chat(self, image_path, system: str, user: str, schema: dict | None = None) -> VLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{_b64(image_path)}"},
                        },
                    ],
                },
            ],
        }
        if schema is not None and self.json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "bilan", "schema": schema, "strict": True},
            }

        started = time.perf_counter()
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=self.timeout,
        )
        latency = time.perf_counter() - started
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        return VLMResponse(
            content=content,
            latency_s=latency,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            raw=data,
            backend=self.backend,
            model=self.model,
        )


def make_client(
    backend: str,
    model: str,
    host: str | None = None,
    max_image_width: int = 1800,
    min_image_width: int | None = None,
):
    if backend == "ollama":
        return OllamaClient(
            model=model,
            host=host,
            max_image_width=max_image_width,
            min_image_width=min_image_width,
        )
    if backend in {"openai", "openai-compatible"}:
        return OpenAICompatibleClient(model=model)
    raise ValueError(f"Backend inconnu : {backend}")
