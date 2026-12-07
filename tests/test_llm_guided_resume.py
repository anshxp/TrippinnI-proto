import json
import os
import tempfile
import unittest
from unittest.mock import patch

from llm_guided.pipeline import LLMGuidedPipeline
from llm_guided.providers import GroqProvider


class _Response:
    def __init__(self, status_code, body, headers=None):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self.body = body
        self.headers = headers or {}
        self.text = json.dumps(body)

    def json(self):
        return self.body


class _TaskProvider:
    def __init__(self, fail_task=None):
        self.calls = []
        self.fail_task = fail_task

    def generate_json(self, prompt, max_output_tokens=4096):
        task = next(
            name for number, name in enumerate(
                ("schema", "quality", "methods", "execution"), start=1
            )
            if f"TASK {number} —" in prompt
        )
        self.calls.append(task)
        if task == self.fail_task:
            raise RuntimeError("simulated provider failure")
        return json.dumps({"task": task})


class ResumeAndRetryTests(unittest.TestCase):
    def _profile(self):
        return {
            "report_version": "test-1",
            "dataset": {"table_name": "test_table", "source_rows_inspected": 10},
            "columns": {"value": {"physical_dtype": "int64", "null_count": 0}},
        }

    def test_successful_task_checkpoints_are_reused_after_later_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            failing = _TaskProvider(fail_task="methods")
            pipeline = LLMGuidedPipeline(provider=failing)

            with self.assertRaisesRegex(RuntimeError, "simulated provider failure"):
                pipeline.analyze_file(self._profile(), temp_dir)

            self.assertEqual(failing.calls, ["schema", "quality", "methods"])
            audit_path = os.path.join(
                temp_dir, "audit", "test_table_llm_audit.jsonl"
            )
            self.assertTrue(os.path.exists(audit_path))

            resumed = _TaskProvider()
            artifact = LLMGuidedPipeline(provider=resumed).analyze_file(
                self._profile(), temp_dir
            )

            self.assertEqual(resumed.calls, ["methods", "execution"])
            self.assertEqual(
                list(artifact["tasks"]),
                ["schema", "quality", "methods", "execution"],
            )
            with open(audit_path, encoding="utf-8") as handle:
                audit = [json.loads(line) for line in handle]
            cache_hits = {
                row["task"] for row in audit if row.get("status") == "cache_hit"
            }
            self.assertEqual(cache_hits, {"schema", "quality"})

    def test_groq_retries_429_and_honors_retry_after(self):
        rate_limited = _Response(
            429, {"error": {"message": "rate limit"}}, {"Retry-After": "1.5"}
        )
        success = _Response(
            200,
            {"choices": [{"message": {"content": '{"ok":true}'}}]},
        )
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), patch(
            "llm_guided.providers.requests.post",
            side_effect=[rate_limited, success],
        ) as post, patch("llm_guided.providers.time.sleep") as sleep:
            provider = GroqProvider()
            result = provider.generate_json("short prompt", max_output_tokens=32)

        self.assertEqual(json.loads(result), {"ok": True})
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(1.5)
        self.assertTrue(
            any(event["event"] == "rate_limit_retry" for event in provider.events)
        )


if __name__ == "__main__":
    unittest.main()
