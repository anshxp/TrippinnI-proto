import json
import unittest

from preprocessing.registry import build_action_registry
from preprocessing.table_plan import generate_table_plan


class _SequenceProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def generate_json(self, prompt, max_output_tokens=4096):
        self.prompts.append(prompt)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class PlannerResponseCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.actions, _ = build_action_registry()

    def test_contradictory_stop_and_actions_get_one_correction(self):
        invalid = {
            "actions": [{
                "action": "flag_iqr_outliers",
                "parameters": {"columns": ["value"]},
                "rationale": "Flag an observed extreme.",
            }],
            "rationale": "A diagnostic action is justified.",
            "stop": True,
            "readiness_status": "ideal",
        }
        valid = {
            "actions": [],
            "rationale": "No further safe action is justified.",
            "stop": True,
            "readiness_status": "ideal",
            "stop_reason": "objective_met",
        }
        provider = _SequenceProvider([json.dumps(invalid), json.dumps(valid)])

        plan = generate_table_plan(provider, {"row_count": 10}, self.actions)

        self.assertEqual(len(provider.prompts), 2)
        self.assertIn("Planner must not stop while proposing actions", provider.prompts[1])
        self.assertEqual(plan["response_correction_attempts"], 1)
        self.assertEqual(plan["actions"], [])
        self.assertTrue(plan["stop"])

    def test_invalid_json_gets_one_correction(self):
        valid = {
            "actions": [],
            "rationale": "No safe action is justified.",
            "stop": True,
            "readiness_status": "blocked",
            "stop_reason": "no_safe_action",
        }
        provider = _SequenceProvider(["not-json", json.dumps(valid)])

        plan = generate_table_plan(provider, {}, self.actions)

        self.assertEqual(len(provider.prompts), 2)
        self.assertIn("Table planner returned invalid JSON", provider.prompts[1])
        self.assertEqual(plan["response_correction_attempts"], 1)

    def test_exhausted_correction_budget_raises_without_returning_plan(self):
        invalid = {
            "actions": [{
                "action": "flag_iqr_outliers",
                "parameters": {"columns": ["value"]},
                "rationale": "Flag an observed extreme.",
            }],
            "rationale": "Contradictory plan.",
            "stop": True,
            "readiness_status": "ideal",
        }
        provider = _SequenceProvider([json.dumps(invalid), json.dumps(invalid)])

        with self.assertRaisesRegex(ValueError, "must not stop while proposing actions"):
            generate_table_plan(provider, {}, self.actions)

        self.assertEqual(len(provider.prompts), 2)

    def test_provider_transport_error_is_not_consumed_as_response_correction(self):
        provider = _SequenceProvider([RuntimeError("ConnectionError: provider unavailable")])

        with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
            generate_table_plan(provider, {}, self.actions)

        self.assertEqual(len(provider.prompts), 1)

    def test_correction_budget_can_be_disabled(self):
        provider = _SequenceProvider(["not-json"])

        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            generate_table_plan(
                provider, {}, self.actions, max_response_corrections=0
            )

        self.assertEqual(len(provider.prompts), 1)


if __name__ == "__main__":
    unittest.main()
