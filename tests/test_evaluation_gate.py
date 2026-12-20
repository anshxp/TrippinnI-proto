import unittest

from orchestration.langgraph_base import _route_after_evaluation, _route_after_validation
from orchestration.runner import _derive_evaluation_gate


class EvaluationGateTests(unittest.TestCase):
    def test_no_regressions_allow_convergence(self):
        gate = _derive_evaluation_gate({
            "status": "completed",
            "integrity": {"issues": []},
            "semantic_issue_count_delta": {"negative_length_of_stay": {
                "before_count": 1, "after_count": 1, "count_delta": 0
            }},
        })
        self.assertTrue(gate["convergence_allowed"])
        self.assertFalse(gate["correction_required"])

    def test_material_integrity_regression_requires_correction(self):
        gate = _derive_evaluation_gate({
            "status": "completed",
            "integrity": {"issues": [{"issue_type": "identifier_value_changed",
                                      "severity": "CRITICAL", "column": "subject_id"}]},
            "semantic_issue_count_delta": {},
        })
        self.assertTrue(gate["correction_required"])
        self.assertFalse(gate["convergence_allowed"])

    def test_severity_aggregate_detects_material_issue_beyond_truncated_details(self):
        gate = _derive_evaluation_gate({
            "status": "completed",
            "integrity": {"issues": [], "severity_counts": {"HIGH": 1, "CRITICAL": 0}},
            "semantic_issue_count_delta": {},
        })
        self.assertTrue(gate["correction_required"])
        self.assertEqual(gate["material_integrity_issue_count"], 1)

    def test_new_semantic_issue_requires_correction(self):
        gate = _derive_evaluation_gate({
            "status": "completed",
            "integrity": {"issues": []},
            "semantic_issue_count_delta": {"negative_length_of_stay": {
                "before_count": 0, "after_count": 1, "count_delta": 1
            }},
        })
        self.assertTrue(gate["correction_required"])

    def test_preexisting_semantic_issue_does_not_force_correction(self):
        gate = _derive_evaluation_gate({
            "status": "completed",
            "integrity": {"issues": []},
            "semantic_issue_count_delta": {"negative_length_of_stay": {
                "before_count": 3, "after_count": 3, "count_delta": 0
            }},
        })
        self.assertFalse(gate["correction_required"])

    def test_failed_evaluation_never_allows_convergence(self):
        gate = _derive_evaluation_gate({"status": "failed"})
        self.assertFalse(gate["evaluation_completed"])
        self.assertFalse(gate["convergence_allowed"])

    def test_regression_overrides_llm_ideal_stop_and_replans(self):
        state = {
            "execution_result": {"status": "completed"},
            "preprocessing_plan": {"stop": True, "actions": [],
                                   "readiness_status": "ideal"},
            "plan_validation": {"valid": True},
            "evaluation_result": {"evaluation_gate": {
                "evaluation_completed": True, "correction_required": True
            }},
            "table_iteration": 1,
            "max_table_iterations": 3,
        }
        self.assertEqual(_route_after_validation(state), "approve_plan")
        self.assertEqual(_route_after_evaluation(state), "plan_table")

    def test_first_round_blocked_noop_materializes_output_then_stops(self):
        state = {
            "preprocessing_plan": {"stop": True, "actions": [],
                                   "readiness_status": "blocked"},
            "plan_validation": {"valid": True},
            "execution_result": {},
        }
        self.assertEqual(_route_after_validation(state), "approve_plan")
        state["execution_result"] = {"status": "completed"}
        self.assertEqual(_route_after_validation(state), "write_audit")

    def test_unresolved_regression_at_iteration_limit_goes_to_audit(self):
        state = {
            "execution_result": {"status": "completed"},
            "evaluation_result": {"evaluation_gate": {
                "evaluation_completed": True, "correction_required": True
            }},
            "table_iteration": 3,
            "max_table_iterations": 3,
        }
        self.assertEqual(_route_after_evaluation(state), "write_audit")


if __name__ == "__main__":
    unittest.main()
