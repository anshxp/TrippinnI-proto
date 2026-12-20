import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_guided.providers import GroqProvider, ProviderRouter


class _Response:
    status_code = 200
    ok = True
    text = ""

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


class _StubProvider:
    def __init__(self, name, payload):
        self.name = name
        self.payload = payload
        self.called = False
        self.events = []
        self.model = f"{name}-test-model"

    def generate_json(self, prompt, max_output_tokens=4096):
        self.called = True
        return json.dumps(self.payload)


class ProviderTests(unittest.TestCase):
    def test_router_fails_over_when_first_provider_returns_wrong_task(self):
        first = _StubProvider("gemini", {"task": "quality"})
        second = _StubProvider("groq", {"task": "schema", "columns": []})
        router = ProviderRouter.__new__(ProviderRouter)
        router.providers = [first, second]

        result = json.loads(
            router.generate_json_validated("prompt", expected_task="schema")
        )

        self.assertEqual(result["task"], "schema")
        self.assertTrue(first.called)
        self.assertTrue(second.called)

    def test_router_persists_correlated_failure_fallback_and_selection_events(self):
        first = _StubProvider("gemini", {"task": "wrong"})
        second = _StubProvider("groq", {"task": "schema"})
        with patch.dict(os.environ, {
            "GEMINI_API_KEY": "test-gemini-key",
            "GROQ_API_KEY": "test-groq-key",
        }):
            router = ProviderRouter(preferred_provider="gemini")
        router.providers = [first, second]

        with tempfile.TemporaryDirectory() as directory:
            event_path = Path(directory) / "audit" / "provider_events.jsonl"
            router.set_audit_sink(event_path, run_id="run-test", component="table_selection")
            self.assertTrue(event_path.exists(), "set_audit_sink must create the JSONL file")
            result = json.loads(
                router.generate_json_validated("sensitive prompt text", expected_task="schema")
            )
            event_log_text = event_path.read_text(encoding="utf-8")
            events = [json.loads(line) for line in event_log_text.splitlines()]

        self.assertEqual(result["task"], "schema")
        self.assertEqual(router.last_provider, "groq")
        names = [event["event"] for event in events]
        self.assertIn("provider_attempt_started", names)
        self.assertIn("provider_failed", names)
        self.assertIn("provider_fallback", names)
        self.assertIn("provider_selected", names)
        self.assertEqual({event["run_id"] for event in events}, {"run-test"})
        self.assertEqual({event["component"] for event in events}, {"table_selection"})
        self.assertEqual(len({event["request_id"] for event in events}), 1)
        self.assertNotIn("sensitive prompt text", event_log_text)
        self.assertTrue(all("api_key" not in event for event in events))

    def test_groq_uses_current_completion_and_json_mode_parameters(self):
        response = _Response({
            "choices": [{"message": {"content": '{"connectivity":"ok"}'}}]
        })
        from contextlib import redirect_stdout
        from io import StringIO

        terminal = StringIO()
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), patch(
            "llm_guided.providers.requests.post", return_value=response
        ) as post, redirect_stdout(terminal):
            provider = GroqProvider()
            result = provider.generate_json("ping", max_output_tokens=512)

        self.assertIn("REQUEST START", terminal.getvalue())
        self.assertIn("HTTP RESPONSE: status=200", terminal.getvalue())
        self.assertEqual(json.loads(result)["connectivity"], "ok")
        request = post.call_args.kwargs
        self.assertEqual(request["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(request["json"]["max_completion_tokens"], 512)
        self.assertEqual(request["json"]["response_format"], {"type": "json_object"})
        self.assertEqual(request["json"]["reasoning_format"], "hidden")


    def test_groq_tpm_guard_uses_token_estimate_and_selection_sized_completion(self):
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "test-key",
            "TRIPPINNI_GROQ_TPM_LIMIT": "8000",
            "TRIPPINNI_GROQ_COMPLETION_TOKEN_RESERVE": "1200",
        }), patch("llm_guided.providers._estimate_prompt_tokens", return_value=7400):
            provider = GroqProvider()
            provider._throttle("x" * 30000, max_output_tokens=512)

        self.assertEqual(provider._token_reservations[-1][1], 7912)


if __name__ == "__main__":
    unittest.main()
