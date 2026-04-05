"""Ollama REST API connector for chat completion and model management."""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from platform.models import InferenceParams


class OllamaConnector:
    """Communication layer with the Ollama REST API."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.client = httpx.AsyncClient(base_url=self.base_url, timeout=120.0)

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        params: InferenceParams,
    ) -> str:
        """Send a chat completion request. Returns the full response text."""
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": params.temperature,
                "top_p": params.top_p,
                "num_predict": params.max_tokens,
            },
        }
        try:
            response = await self.client.post("/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
            return data.get("message", {}).get("content", "")
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Failed to connect to Ollama at {self.base_url}/api/chat: {exc}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama API error at {self.base_url}/api/chat: "
                f"HTTP {exc.response.status_code}"
            ) from exc

    async def chat_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        params: InferenceParams,
    ) -> AsyncIterator[str]:
        """Stream chat completion tokens as an async generator."""
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": params.temperature,
                "top_p": params.top_p,
                "num_predict": params.max_tokens,
            },
        }
        try:
            async with self.client.stream(
                "POST", "/api/chat", json=payload
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Failed to connect to Ollama at {self.base_url}/api/chat: {exc}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama API error at {self.base_url}/api/chat: "
                f"HTTP {exc.response.status_code}"
            ) from exc

    async def list_models(self) -> list[dict[str, Any]]:
        """Query Ollama for available models via the /api/tags endpoint."""
        try:
            response = await self.client.get("/api/tags")
            response.raise_for_status()
            data = response.json()
            return data.get("models", [])
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Failed to connect to Ollama at {self.base_url}/api/tags: {exc}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama API error at {self.base_url}/api/tags: "
                f"HTTP {exc.response.status_code}"
            ) from exc

    async def verify_model(self, model_name: str) -> bool:
        """Check if a model is available in Ollama."""
        try:
            models = await self.list_models()
            return any(m.get("name") == model_name for m in models)
        except (ConnectionError, RuntimeError):
            return False

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self.client.aclose()
