from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from collections import deque
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


class ProviderError(RuntimeError):
    """Raised when a hosted LLM provider cannot return usable JSON."""


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    try:
        return max(minimum, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


def _retry_delay(response: requests.Response, attempt: int) -> float:
    """Honor Retry-After/provider reset hints, then parse common body hints."""
    headers = getattr(response, "headers", {}) or {}
    retry_after = headers.get("Retry-After") or headers.get("retry-after")
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            try:
                parsed = parsedate_to_datetime(str(retry_after))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                return max(0.0, (parsed - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass

    for header in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        value = headers.get(header)
        if value:
            parts = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m)", str(value), flags=re.IGNORECASE)
            if parts:
                seconds = 0.0
                for amount, unit in parts:
                    factor = {"ms": 0.001, "s": 1.0, "m": 60.0}[unit.lower()]
                    seconds += float(amount) * factor
                return max(0.0, seconds)

    try:
        body = response.json()
        message = json.dumps(body)
    except (ValueError, TypeError):
        message = getattr(response, "text", "") or ""
    match = re.search(
        r"(?:try again|retry|resets?)(?: in| after| at)?\s*(\d+(?:\.\d+)?)\s*(ms|milliseconds?|s|sec|seconds?|m|min|minutes?)",
        message,
        flags=re.IGNORECASE,
    )
    if match:
        amount = float(match.group(1))
        unit = match.group(2).lower()
        if unit.startswith("m") and unit not in {"ms", "millisecond", "milliseconds"}:
            amount *= 60
        elif unit in {"ms", "millisecond", "milliseconds"}:
            amount /= 1000
        return max(0.0, amount)
    return min(2 ** attempt, 30.0)


def _response_error(provider: str, response: requests.Response) -> ProviderError:
    try:
        detail = response.json()
    except ValueError:
        detail = response.text
    return ProviderError(f"{provider} HTTP {response.status_code}: {str(detail)[:1000]}")


def _estimate_prompt_tokens(prompt: str, model: str = "") -> int:
    """Estimate prompt tokens with the model tokenizer when available.

    GPT-OSS uses the o200k vocabulary. Other configured models use the
    cl100k fallback. If tiktoken is unavailable, use a conservative
    character-based estimate with a 15% safety margin.
    """
    try:
        import tiktoken

        encoding_name = "o200k_base" if "gpt-oss" in model.lower() else "cl100k_base"
        return max(1, len(tiktoken.get_encoding(encoding_name).encode(prompt)))
    except Exception:
        return max(1, math.ceil((len(prompt) / 4) * 1.15))


class LLMProvider:
    name = "unknown"

    def __init__(self):
        self.events: list[dict] = []
        self._last_request_at = 0.0
        self._token_reservations: deque[tuple[float, int]] = deque()
        self.disabled_for_run = False
        self.disabled_reason: str | None = None
        self._event_context: dict = {}
        self._audit_sink: Path | None = None

    def set_audit_sink(self, path: str | Path, *, run_id: str, component: str) -> None:
        """Persist provider events as append-only JSONL without prompts or credentials."""
        self._audit_sink = Path(path)
        self._audit_sink.parent.mkdir(parents=True, exist_ok=True)
        self._event_context = {
            "run_id": run_id,
            "component": component,
        }

    def _write_audit_event(self, event: dict) -> None:
        if self._audit_sink is None:
            return
        with self._audit_sink.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
            stream.flush()

    def _record(self, event: str, **details) -> None:
        item = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": self.name,
            "event": event,
            **getattr(self, "_event_context", {}),
            **details,
        }
        self.events.append(item)
        self._write_audit_event(item)

    def _terminal_log(self, message: str) -> None:
        """Write concise provider diagnostics without exposing prompts or credentials."""
        timestamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        print(f"[LLM {timestamp}] [{self.name.upper()}] {message}", flush=True)

    def _throttle(self, prompt: str, max_output_tokens: int) -> None:
        """Conservative in-process pacing for Gemini RPM and Groq TPM limits."""
        now = time.monotonic()
        if self.name == "gemini":
            interval = max(0.0, float(os.getenv("TRIPPINNI_GEMINI_MIN_INTERVAL_SECONDS", "4.2")))
            wait = interval - (now - self._last_request_at)
            if wait > 0:
                self._record("throttle_wait", seconds=round(wait, 3), limit="requests_per_minute")
                self._terminal_log(
                    f"THROTTLE WAIT: Gemini request pacing; sleeping {wait:.1f}s "
                    f"(configured minimum interval={interval:.1f}s)."
                )
                time.sleep(wait)
        elif self.name == "groq":
            limit = _env_int("TRIPPINNI_GROQ_TPM_LIMIT", 8000, 1)
            reserve = _env_int("TRIPPINNI_GROQ_COMPLETION_TOKEN_RESERVE", 1200, 0)
            prompt_tokens = _estimate_prompt_tokens(prompt, getattr(self, "model", ""))
            estimated = prompt_tokens + min(max_output_tokens, reserve)
            if estimated > limit:
                raise ProviderError(
                    f"Estimated Groq request budget ({estimated} tokens) exceeds configured "
                    f"TPM budget ({limit}); reduce prompt/output or raise the limit."
                )
            while True:
                while self._token_reservations and now - self._token_reservations[0][0] >= 60:
                    self._token_reservations.popleft()
                used = sum(tokens for _, tokens in self._token_reservations)
                if used + estimated <= limit or not self._token_reservations:
                    break
                wait = max(0.01, 60 - (now - self._token_reservations[0][0]))
                self._record(
                    "throttle_wait",
                    seconds=round(wait, 3),
                    limit="estimated_tokens_per_minute",
                    estimated_request_tokens=estimated,
                    estimated_tokens_in_window=used,
                    configured_tpm_limit=limit,
                )
                self._terminal_log(
                    f"THROTTLE WAIT: estimated request={estimated:,} tokens; "
                    f"rolling-window reservations={used:,}/{limit:,} tokens; "
                    f"sleeping {wait:.1f}s until an earlier reservation expires."
                )
                time.sleep(wait)
                now = time.monotonic()
            self._token_reservations.append((time.monotonic(), estimated))
        self._last_request_at = time.monotonic()

    def _post(self, url: str, *, headers: dict, payload: dict, prompt: str,
              max_output_tokens: int, provider_label: str) -> requests.Response:
        self._throttle(prompt, max_output_tokens)
        model = getattr(self, "model", "unknown")
        self._terminal_log(
            f"REQUEST START: model={model}; prompt_chars={len(prompt):,}; "
            f"max_output_tokens={max_output_tokens:,}."
        )
        request_started = time.monotonic()
        retries = _env_int("TRIPPINNI_LLM_429_MAX_RETRIES", 5, 0)
        max_wait = _env_int("TRIPPINNI_LLM_RETRY_MAX_WAIT_SECONDS", 120, 1)
        for attempt in range(retries + 1):
            self._record("http_request_started", http_attempt=attempt + 1)
            try:
                response = requests.post(
                    url, headers=headers, json=payload, timeout=(15, 180)
                )
            except requests.RequestException as exc:
                self._record(
                    "connection_error",
                    http_attempt=attempt + 1,
                    error_type=type(exc).__name__,
                )
                self._terminal_log(
                    f"REQUEST ERROR after {time.monotonic() - request_started:.1f}s: "
                    f"{type(exc).__name__}: {exc}"
                )
                raise ProviderError(
                    f"{provider_label} connection error: {type(exc).__name__}: {exc}"
                ) from exc
            self._record(
                "http_response_received",
                http_attempt=attempt + 1,
                status_code=getattr(response, "status_code", None),
                elapsed_seconds=round(time.monotonic() - request_started, 3),
            )
            if getattr(response, "status_code", 200) != 429:
                self._terminal_log(
                    f"HTTP RESPONSE: status={getattr(response, 'status_code', 'unknown')}; "
                    f"elapsed={time.monotonic() - request_started:.1f}s."
                )
                return response
            try:
                rate_limit_body = json.dumps(response.json()).casefold()
            except (ValueError, TypeError):
                rate_limit_body = str(getattr(response, "text", "")).casefold()
            daily_quota_exhausted = (
                "tokens per day" in rate_limit_body
                or re.search(r"\btpd\b", rate_limit_body) is not None
                or "daily token quota" in rate_limit_body
                or "token limit per day" in rate_limit_body
            )
            if daily_quota_exhausted:
                self.disabled_for_run = True
                self.disabled_reason = "daily_token_quota_exhausted"
                self._record("provider_cooldown", reason=self.disabled_reason, status_code=429)
                self._terminal_log(
                    "DAILY TOKEN QUOTA EXHAUSTED: disabling this provider for the remainder "
                    "of the current run; the router will use the next configured provider."
                )
                raise _response_error(provider_label, response)
            if attempt >= retries:
                self._record("rate_limit_exhausted", attempt=attempt + 1)
                raise _response_error(provider_label, response)
            delay = _retry_delay(response, attempt)
            if delay > max_wait:
                self._record(
                    "rate_limit_wait_exceeds_cap",
                    attempt=attempt + 1,
                    requested_wait_seconds=round(delay, 3),
                    max_wait_seconds=max_wait,
                )
                raise _response_error(provider_label, response)
            self._record(
                "rate_limit_retry",
                attempt=attempt + 1,
                wait_seconds=round(delay, 3),
            )
            self._terminal_log(
                f"HTTP 429 RATE LIMIT: retry {attempt + 1}/{retries} "
                f"after {delay:.1f}s (provider Retry-After/reset guidance)."
            )
            time.sleep(delay)
        raise ProviderError(f"{provider_label} retry loop exited unexpectedly")

    def generate_json(self, prompt: str, max_output_tokens: int = 4096) -> str:
        raise NotImplementedError


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self):
        super().__init__()
        self.key = os.getenv("GROQ_API_KEY", "").strip()
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
        if not self.key:
            raise ProviderError("GROQ_API_KEY is not configured")

    def generate_json(self, prompt: str, max_output_tokens: int = 4096) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Return only one valid JSON object. Do not use markdown fences."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "max_completion_tokens": max_output_tokens,
            "response_format": {"type": "json_object"},
        }
        if self.model.startswith("openai/gpt-oss-"):
            payload["reasoning_format"] = "hidden"

        response = self._post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            payload=payload, prompt=prompt, max_output_tokens=max_output_tokens,
            provider_label="Groq",
        )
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
        self._record("request_succeeded", model=self.model)
        return content.strip()


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self):
        super().__init__()
        self.key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        if not self.key:
            raise ProviderError("GEMINI_API_KEY is not configured")

    def generate_json(self, prompt: str, max_output_tokens: int = 4096) -> str:
        model_path = quote(self.model, safe="-._")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_path}:generateContent"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": max_output_tokens,
                "responseMimeType": "application/json",
            },
        }
        response = self._post(
            url,
            headers={"x-goog-api-key": self.key, "Content-Type": "application/json"},
            payload=payload, prompt=prompt, max_output_tokens=max_output_tokens,
            provider_label="Gemini",
        )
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
            raise ProviderError(f"Gemini returned no candidates: {str(body.get('promptFeedback', body))[:700]}")
        candidate = candidates[0]
        finish_reason = candidate.get("finishReason")
        parts = (candidate.get("content") or {}).get("parts") or []
        content = "".join(
            part.get("text", "") for part in parts if isinstance(part, dict)
        ).strip()
        if not content:
            raise ProviderError(
                f"Gemini returned no text (finishReason={finish_reason!r}; response={str(body)[:700]})"
            )
        if finish_reason == "MAX_TOKENS":
            raise ProviderError(
                "Gemini hit the output-token limit; increase max_output_tokens or reduce the profile prompt"
            )
        self._record("request_succeeded", model=self.model)
        return content


class ProviderRouter(LLMProvider):
    """Configurable preferred-provider routing with sequential Gemini/Groq failover."""

    name = "provider-router"

    def __init__(self, preferred_provider: str | None = None):
        super().__init__()
        preferred = (preferred_provider or os.getenv("TRIPPINNI_LLM_GUIDED_PROVIDER", "gemini")).strip().lower()
        if preferred not in {"gemini", "groq", "auto"}:
            raise ProviderError("Preferred provider must be 'gemini', 'groq', or 'auto'.")
        self.providers: list[LLMProvider] = []
        if os.getenv("GEMINI_API_KEY", "").strip():
            self.providers.append(GeminiProvider())
        if os.getenv("GROQ_API_KEY", "").strip():
            self.providers.append(GroqProvider())
        if not self.providers:
            raise ProviderError(
                "No LLM API key found. Set GEMINI_API_KEY and/or GROQ_API_KEY in .env."
            )
        if preferred != "auto":
            self.providers.sort(key=lambda provider: provider.name != preferred)
        self.preferred_provider = preferred
        self.last_provider: str | None = None
        self.last_model: str | None = None

    @property
    def events(self) -> list[dict]:
        return self._events

    @events.setter
    def events(self, value: list[dict]) -> None:
        self._events = value

    def set_audit_sink(self, path: str | Path, *, run_id: str, component: str) -> None:
        """Configure the router's append-only JSONL audit stream."""
        self._audit_sink = Path(path)
        self._audit_sink.parent.mkdir(parents=True, exist_ok=True)
        self._audit_sink.touch(exist_ok=True)
        self._event_context = {"run_id": run_id, "component": component}

    def _record(self, event: str, **details) -> None:
        # Keep router events in the same durable stream as provider-native events.
        item = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": self.name,
            "event": event,
            **getattr(self, "_event_context", {}),
            **details,
        }
        self._events.append(item)
        self._write_audit_event(item)

    def _capture_provider_events(self, provider, context: dict) -> None:
        provider_events = list(getattr(provider, "events", []) or [])
        for event in provider_events:
            item = {
                **event,
                **context,
                "provider": provider.name,
                "model": event.get("model") or getattr(provider, "model", None),
            }
            self.events.append(item)
            # Provider-native events are written at occurrence time by the provider;
            # injected/test providers without request context are persisted here.
            if not event.get("request_id"):
                self._write_audit_event(item)
        if hasattr(provider, "events"):
            provider.events.clear()

    @staticmethod
    def _failure_category(exc: Exception) -> str:
        message = str(exc).casefold()
        if "daily_token_quota_exhausted" in message or "tokens per day" in message or "tpd" in message:
            return "daily_quota"
        if "429" in message or "rate limit" in message:
            return "rate_limit"
        if "connection" in message or isinstance(exc, requests.RequestException):
            return "connection"
        if "json" in message or "response" in message or "task mismatch" in message:
            return "invalid_response"
        if "http" in message:
            return "http_error"
        return "provider_error"

    def _generate(self, prompt: str, max_output_tokens: int,
                  expected_task: str | None = None) -> str:
        # Also support lightweight injected routers created with __new__ in tests.
        if not hasattr(self, "_events"):
            self._events = []
        if not hasattr(self, "last_provider"):
            self.last_provider = None
        if not hasattr(self, "_event_context"):
            self._event_context = {}
        if not hasattr(self, "_audit_sink"):
            self._audit_sink = None
        self.last_provider = None
        self.last_model = None
        request_id = str(uuid.uuid4())
        request_context = {
            **self._event_context,
            "request_id": request_id,
            "task": expected_task or "unspecified",
        }
        previous_context = self._event_context
        self._event_context = request_context
        errors = []
        try:
            for provider_index, provider in enumerate(self.providers):
                provider_attempt = provider_index + 1
                attempt_context = {
                    **request_context,
                    "provider_attempt": provider_attempt,
                    "model": getattr(provider, "model", None),
                }
                if getattr(provider, "disabled_for_run", False):
                    reason = getattr(provider, "disabled_reason", "provider_disabled")
                    self._record(
                        "provider_skipped", provider=provider.name,
                        provider_attempt=provider_attempt, reason=reason,
                    )
                    errors.append(f"{provider.name}: skipped ({reason})")
                    continue
                self._record(
                    "provider_attempt_started",
                    attempted_provider=provider.name,
                    model=getattr(provider, "model", None),
                    provider_attempt=provider_attempt,
                )
                original_provider_context = getattr(provider, "_event_context", {})
                original_provider_sink = getattr(provider, "_audit_sink", None)
                provider._event_context = attempt_context
                provider._audit_sink = self._audit_sink
                try:
                    raw = provider.generate_json(prompt, max_output_tokens)
                    parsed = json.loads(raw)
                    if not isinstance(parsed, dict):
                        raise ProviderError("Response is valid JSON but is not a JSON object")
                    if expected_task is not None and parsed.get("task") != expected_task:
                        raise ProviderError(
                            f"Response JSON task mismatch: expected {expected_task!r}, got {parsed.get('task')!r}"
                        )
                    self._capture_provider_events(provider, attempt_context)
                    self.last_provider = provider.name
                    self.last_model = getattr(provider, "model", None)
                    self._record(
                        "provider_selected", selected=provider.name,
                        model=self.last_model, provider_attempt=provider_attempt,
                    )
                    self._terminal_log(
                        f"PROVIDER SELECTED: {provider.name}; model={self.last_model or 'unknown'}; "
                        f"task={expected_task or 'unspecified'}."
                    )
                    return raw
                except Exception as exc:
                    self._capture_provider_events(provider, attempt_context)
                    category = self._failure_category(exc)
                    self._record(
                        "provider_failed",
                        attempted_provider=provider.name,
                        model=getattr(provider, "model", None),
                        provider_attempt=provider_attempt,
                        error_type=type(exc).__name__,
                        failure_category=category,
                    )
                    self._terminal_log(
                        f"PROVIDER FAILED: {provider.name}; {type(exc).__name__}: {exc}. "
                        "Trying the next configured provider if available."
                    )
                    errors.append(f"{provider.name}: {type(exc).__name__}: {exc}")
                    if provider_index + 1 < len(self.providers):
                        self._record(
                            "provider_fallback",
                            from_provider=provider.name,
                            to_provider=self.providers[provider_index + 1].name,
                            provider_attempt=provider_attempt,
                            failure_category=category,
                        )
                finally:
                    provider._event_context = original_provider_context
                    provider._audit_sink = original_provider_sink
            raise ProviderError(
                "All configured LLM providers failed"
                + (f" for task {expected_task!r}" if expected_task else "")
                + ": " + " | ".join(errors)
            )
        finally:
            self._event_context = previous_context

    def generate_json(self, prompt: str, max_output_tokens: int = 4096) -> str:
        return self._generate(prompt, max_output_tokens)

    def generate_json_validated(self, prompt: str, expected_task: str,
                                max_output_tokens: int = 4096) -> str:
        return self._generate(prompt, max_output_tokens, expected_task=expected_task)


def check_provider_connectivity() -> dict[str, str]:
    configured = []
    if os.getenv("GEMINI_API_KEY", "").strip():
        configured.append(GeminiProvider())
    if os.getenv("GROQ_API_KEY", "").strip():
        configured.append(GroqProvider())
    if not configured:
        raise ProviderError("No API keys loaded. Add GEMINI_API_KEY and/or GROQ_API_KEY to .env.")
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
