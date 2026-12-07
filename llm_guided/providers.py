from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import quote

import requests
from dotenv import load_dotenv


# Load the repository-local .env even when this module is run directly for
# connectivity diagnostics (outside the normal config/orchestrator import path).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


class ProviderError(RuntimeError):
    """Raised when a hosted LLM provider cannot return usable JSON."""


class LLMProvider:
    name = "unknown"

    def generate_json(self, prompt: str, max_output_tokens: int = 4096) -> str:
        raise NotImplementedError


def _response_error(provider: str, response: requests.Response) -> ProviderError:
    try:
        detail = response.json()
    except ValueError:
        detail = response.text
    detail = str(detail)[:1000]
    return ProviderError(f"{provider} HTTP {response.status_code}: {detail}")


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self):
        self.key = os.getenv("GROQ_API_KEY", "").strip()
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
        if not self.key:
            raise ProviderError("GROQ_API_KEY is not configured")

    def generate_json(self, prompt: str, max_output_tokens: int = 4096) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Return only one valid JSON object. Do not use markdown fences.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "max_completion_tokens": max_output_tokens,
            "response_format": {"type": "json_object"},
        }
        # GPT-OSS requires reasoning_format=hidden or parsed when JSON mode is
        # enabled. This is harmless for the configured GPT-OSS default.
        if self.model.startswith("openai/gpt-oss-"):
            payload["reasoning_format"] = "hidden"

        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=(15, 180),
            )
        except requests.RequestException as exc:
            raise ProviderError(f"Groq connection error: {type(exc).__name__}: {exc}") from exc

        if not response.ok:
            raise _response_error("Groq", response)
        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                f"Groq returned an unexpected response structure: {response.text[:500]}"
            ) from exc
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("Groq returned an empty message")
        return content.strip()


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self):
        self.key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        if not self.key:
            raise ProviderError("GEMINI_API_KEY is not configured")

    def generate_json(self, prompt: str, max_output_tokens: int = 4096) -> str:
        model_path = quote(self.model, safe="-._")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_path}:generateContent"
        )
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": max_output_tokens,
                "responseMimeType": "application/json",
            },
        }
        try:
            response = requests.post(
                url,
                headers={
                    "x-goog-api-key": self.key,
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=(15, 180),
            )
        except requests.RequestException as exc:
            raise ProviderError(
                f"Gemini connection error: {type(exc).__name__}: {exc}"
            ) from exc

        if not response.ok:
            raise _response_error("Gemini", response)
        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderError(
                f"Gemini returned a non-JSON HTTP response: {response.text[:500]}"
            ) from exc

        candidates = body.get("candidates") or []
        if not candidates:
            feedback = body.get("promptFeedback", body)
            raise ProviderError(f"Gemini returned no candidates: {str(feedback)[:700]}")

        candidate = candidates[0]
        finish_reason = candidate.get("finishReason")
        parts = (candidate.get("content") or {}).get("parts") or []
        text_parts = [part.get("text", "") for part in parts if isinstance(part, dict)]
        content = "".join(text_parts).strip()
        if not content:
            raise ProviderError(
                "Gemini returned no text "
                f"(finishReason={finish_reason!r}; response={str(body)[:700]})"
            )
        if finish_reason == "MAX_TOKENS":
            raise ProviderError(
                "Gemini hit the output-token limit; increase max_output_tokens or reduce the profile prompt"
            )
        return content


class ProviderRouter(LLMProvider):
    """Gemini-first sequential failover to Groq, with task-output validation."""

    name = "provider-router"

    def __init__(self):
        self.providers: list[LLMProvider] = []
        if os.getenv("GEMINI_API_KEY", "").strip():
            self.providers.append(GeminiProvider())
        if os.getenv("GROQ_API_KEY", "").strip():
            self.providers.append(GroqProvider())
        if not self.providers:
            raise ProviderError(
                "No LLM API key found. Set GEMINI_API_KEY and/or GROQ_API_KEY "
                "in the repository .env file."
            )

    def _generate(
        self,
        prompt: str,
        max_output_tokens: int,
        expected_task: str | None = None,
    ) -> str:
        errors = []
        for provider in self.providers:
            try:
                raw = provider.generate_json(prompt, max_output_tokens)
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ProviderError("Response is valid JSON but is not a JSON object")
                if expected_task is not None and parsed.get("task") != expected_task:
                    raise ProviderError(
                        "Response JSON task mismatch: "
                        f"expected {expected_task!r}, got {parsed.get('task')!r}"
                    )
                return raw
            except Exception as exc:
                errors.append(f"{provider.name}: {type(exc).__name__}: {exc}")

        raise ProviderError(
            "All configured LLM providers failed"
            + (f" for task {expected_task!r}" if expected_task else "")
            + ": "
            + " | ".join(errors)
        )

    def generate_json(self, prompt: str, max_output_tokens: int = 4096) -> str:
        return self._generate(prompt, max_output_tokens)

    def generate_json_validated(
        self,
        prompt: str,
        expected_task: str,
        max_output_tokens: int = 4096,
    ) -> str:
        return self._generate(prompt, max_output_tokens, expected_task=expected_task)


def check_provider_connectivity() -> dict[str, str]:
    """Make a minimal live request to each configured provider independently."""
    configured = []
    if os.getenv("GEMINI_API_KEY", "").strip():
        configured.append(GeminiProvider())
    if os.getenv("GROQ_API_KEY", "").strip():
        configured.append(GroqProvider())
    if not configured:
        raise ProviderError(
            "No API keys loaded. Add GEMINI_API_KEY and/or GROQ_API_KEY to .env."
        )

    prompt = 'Return exactly this JSON object: {"connectivity":"ok"}'
    results = {}
    for provider in configured:
        try:
            raw = provider.generate_json(prompt, max_output_tokens=512)
            parsed = json.loads(raw)
            if not isinstance(parsed, dict) or parsed.get("connectivity") != "ok":
                raise ProviderError(f"Unexpected test response: {raw[:300]}")
            results[provider.name] = "OK"
        except Exception as exc:
            results[provider.name] = f"FAILED: {type(exc).__name__}: {exc}"
    return results


if __name__ == "__main__":
    statuses = check_provider_connectivity()
    for provider_name, status in statuses.items():
        print(f"{provider_name}: {status}")
    if not any(status == "OK" for status in statuses.values()):
        raise SystemExit(1)
