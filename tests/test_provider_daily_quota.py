import json
import os
import unittest
from unittest.mock import patch

from llm_guided.providers import GroqProvider, ProviderRouter


class _DailyQuotaResponse:
    status_code = 429
    ok = False
    headers = {}
    text = "tokens per day (TPD) limit reached"

    def json(self):
        return {"error": {"message": self.text}}


class _ProviderStub:
    def __init__(self, name, payload, disabled=False):
        self.name = name
        self.payload = payload
        self.disabled_for_run = disabled
        self.disabled_reason = "daily_token_quota_exhausted" if disabled else None
        self.events = []
        self.called = False

    def generate_json(self, prompt, max_output_tokens=4096):
        self.called = True
        return json.dumps(self.payload)


class DailyQuotaTests(unittest.TestCase):
    def test_daily_token_quota_disables_provider_without_retry_sleep(self):
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "test-key",
            "TRIPPINNI_LLM_429_MAX_RETRIES": "5",
        }), patch(
            "llm_guided.providers.requests.post", return_value=_DailyQuotaResponse()
        ) as post, patch("llm_guided.providers.time.sleep") as sleep:
            provider = GroqProvider()
            with self.assertRaisesRegex(Exception, "tokens per day"):
                provider.generate_json("short test prompt", max_output_tokens=128)

        self.assertTrue(provider.disabled_for_run)
        self.assertEqual(provider.disabled_reason, "daily_token_quota_exhausted")
        self.assertEqual(post.call_count, 1)
        self.assertTrue(any(event.get("event") == "provider_cooldown" for event in provider.events))
        sleep.assert_not_called()

    def test_router_skips_provider_disabled_for_daily_quota(self):
        exhausted = _ProviderStub("groq", {"task": "x"}, disabled=True)
        healthy = _ProviderStub("gemini", {"task": "x"})
        router = ProviderRouter.__new__(ProviderRouter)
        router.providers = [exhausted, healthy]
        router._events = []
        router.last_provider = None
        router.last_model = None

        result = json.loads(router.generate_json("prompt"))

        self.assertEqual(result["task"], "x")
        self.assertFalse(exhausted.called)
        self.assertTrue(healthy.called)
        self.assertEqual(router.last_provider, "gemini")
        self.assertTrue(any(event.get("event") == "provider_skipped" for event in router.events))


if __name__ == "__main__":
    unittest.main()
