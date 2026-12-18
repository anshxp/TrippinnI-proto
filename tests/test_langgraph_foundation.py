"""Tests for the LangGraph orchestration foundation."""
import unittest

try:
    from langgraph.checkpoint.memory import InMemorySaver
    from orchestration.langgraph_base import REQUIRED_NODE_NAMES, build_workflow_graph
except ImportError:
    InMemorySaver = None
    REQUIRED_NODE_NAMES = ()
    build_workflow_graph = None


@unittest.skipIf(build_workflow_graph is None, "LangGraph dependency is not installed")
class LangGraphFoundationTests(unittest.TestCase):
    def _handlers(self):
        return {name: (lambda state: {}) for name in REQUIRED_NODE_NAMES}

    def test_all_handlers_are_required(self):
        with self.assertRaisesRegex(ValueError, "Missing LangGraph node handlers"):
            build_workflow_graph({})

    def test_graph_compiles_and_exposes_expected_nodes(self):
        graph = build_workflow_graph(self._handlers(), checkpointer=InMemorySaver())
        names = set(graph.get_graph().nodes)
        self.assertTrue({"select_table", "plan_table", "execute_table", "write_audit", "evaluate_cross_table_integrity"} <= names)


    def test_graph_routes_through_one_table_and_stops_at_limit(self):
        calls = []

        def initialize(state):
            calls.append("initialize")
            return {"max_files": 1, "remaining_tables": ["table_a"], "selected_tables": [], "completed_tables": []}

        def profile_dataset(state):
            calls.append("profile_dataset")
            return {}

        def select_table(state):
            calls.append("select_table")
            return {"current_table": "table_a", "selected_tables": ["table_a"]}

        def profile_table(state):
            calls.append("profile_table")
            return {}

        def plan_table(state):
            calls.append("plan_table")
            return {"plan_attempts": 1}

        def validate_plan(state):
            calls.append("validate_plan")
            return {"plan_validation": {"valid": True}}

        def approve_plan(state):
            calls.append("approve_plan")
            return {"approval_required": False}

        def execute_table(state):
            calls.append("execute_table")
            return {"execution_result": {"status": "completed"}}

        def profile_after(state):
            calls.append("profile_after")
            return {}

        def evaluate_table(state):
            calls.append("evaluate_table")
            return {"evaluation_result": {"correction_required": False}}

        def write_audit(state):
            calls.append("write_audit")
            return {"remaining_tables": [], "completed_tables": [{"table": "table_a"}]}

        handlers = {
            "initialize": initialize,
            "profile_dataset": profile_dataset,
            "select_table": select_table,
            "profile_table": profile_table,
            "plan_table": plan_table,
            "validate_plan": validate_plan,
            "approve_plan": approve_plan,
            "execute_table": execute_table,
            "profile_after": profile_after,
            "evaluate_table": evaluate_table,
            "write_audit": write_audit,
            "evaluate_cross_table_integrity": lambda state: calls.append("evaluate_cross_table_integrity") or {},
        }
        graph = build_workflow_graph(handlers, checkpointer=InMemorySaver())
        result = graph.invoke({}, {"configurable": {"thread_id": "test-one-table"}})

        self.assertEqual(result["completed_tables"], [{"table": "table_a"}])
        self.assertEqual(calls.count("select_table"), 1)
        self.assertEqual(calls[-1], "evaluate_cross_table_integrity")

    def test_unknown_handlers_are_rejected(self):
        handlers = self._handlers()
        handlers["unregistered"] = lambda state: {}
        with self.assertRaisesRegex(ValueError, "Unknown LangGraph node handlers"):
            build_workflow_graph(handlers)


if __name__ == "__main__":
    unittest.main()
