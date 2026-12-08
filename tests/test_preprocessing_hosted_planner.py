import json
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import pandas as pd

from preprocessing.agent import ActionSpec, HostedLLMPlanner
from preprocessing.runtime import run_dataframe
from llm_guided.providers import ProviderRouter


class FakeHostedProvider:
    name = "provider-router"
    last_provider = "gemini"
    last_model = "test-gemini-model"
    providers = []

    def __init__(self, response):
        self.response = response
        self.prompts = []

    def generate_json(self, prompt, max_output_tokens=4096):
        self.prompts.append((prompt, max_output_tokens))
        return json.dumps(self.response)


class HostedPlannerTests(unittest.TestCase):
    def test_planner_uses_injected_hosted_provider_and_returns_json_decision(self):
        provider = FakeHostedProvider({
            "action": "missingness_report",
            "parameters": {},
            "rationale": "Profile indicates missing values.",
            "stop": False,
        })
        planner = HostedLLMPlanner(provider=provider)
        decision = planner.choose_action(
            {"row_count": 10},
            [ActionSpec("missingness_report", "rule", "Summarize missingness")],
            [],
        )

        self.assertEqual(decision["action"], "missingness_report")
        self.assertEqual(len(provider.prompts), 1)
        self.assertIn("available_actions", provider.prompts[0][0])
        self.assertEqual(provider.prompts[0][1], 2048)

    def test_dataframe_runtime_uses_hosted_provider_and_records_model(self):
        provider = FakeHostedProvider({
            "action": "stop",
            "parameters": {},
            "rationale": "No justified action.",
            "stop": True,
        })
        frame = pd.DataFrame({"subject_id": [1, 2], "age": [40, 55]})

        with tempfile.TemporaryDirectory() as temp:
            report = run_dataframe(
                frame,
                file_name="patients_chunk.csv",
                output_dir=Path(temp),
                provider=provider,
                max_iterations=1,
            )

            self.assertEqual(report["provider"], "gemini")
            self.assertEqual(report["model"], "test-gemini-model")
            self.assertTrue(Path(report["output_file"]).is_file())
            self.assertEqual(len(provider.prompts), 1)
            output = pd.read_csv(report["output_file"])
            self.assertEqual(len(output), len(frame))
            self.assertEqual(list(output.columns), list(frame.columns))


    def test_provider_router_honors_preprocessing_stage_preference(self):
        class StubProvider:
            def __init__(self, name):
                self.name = name
                self.model = name + "-test-model"
                self.events = []

        with patch.dict(os.environ, {"GEMINI_API_KEY": "gemini-test", "GROQ_API_KEY": "groq-test"}, clear=True):
            with patch("llm_guided.providers.GeminiProvider", return_value=StubProvider("gemini")):
                with patch("llm_guided.providers.GroqProvider", return_value=StubProvider("groq")):
                    router = ProviderRouter(preferred_provider="groq")

        self.assertEqual([provider.name for provider in router.providers], ["groq", "gemini"])
        self.assertEqual(router.preferred_provider, "groq")


if __name__ == "__main__":
    unittest.main()
