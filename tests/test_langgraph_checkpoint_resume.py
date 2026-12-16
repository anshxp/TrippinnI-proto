import tempfile
import unittest
from pathlib import Path

from orchestration.langgraph_base import build_workflow_graph, open_sqlite_checkpointer


class LangGraphCheckpointResumeTests(unittest.TestCase):
    def test_interrupted_graph_resumes_from_last_completed_node(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "resume.sqlite"
            calls = {"initialize": 0, "profile_dataset": 0}

            def initialize(state):
                calls["initialize"] += 1
                return {"run_id": "resume-test", "status": "running", "max_files": 1,
                        "remaining_tables": ["table_a"], "selected_tables": [], "completed_tables": []}

            def profile_dataset(state):
                calls["profile_dataset"] += 1
                if calls["profile_dataset"] == 1:
                    raise RuntimeError("simulated interruption after initialize checkpoint")
                return {"schema_map_path": "resume-test-profiled"}

            def stop_selection(state):
                return {"current_table": "STOP"}

            def noop(state):
                return {}

            handlers = {
                "initialize": initialize,
                "profile_dataset": profile_dataset,
                "select_table": stop_selection,
                "profile_table": noop,
                "plan_table": noop,
                "validate_plan": noop,
                "approve_plan": noop,
                "execute_table": noop,
                "profile_after": noop,
                "evaluate_table": noop,
                "write_audit": noop,
                "evaluate_cross_table_integrity": noop,
            }
            config = {"configurable": {"thread_id": "resume-test"}}
            with open_sqlite_checkpointer(checkpoint) as saver:
                graph = build_workflow_graph(handlers, checkpointer=saver)
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    graph.invoke({"max_files": 1}, config)
                snapshot = graph.get_state(config)
                self.assertTrue(snapshot.next)
                final_state = graph.invoke(None, config)

            self.assertEqual(calls["initialize"], 1)
            self.assertEqual(calls["profile_dataset"], 2)
            self.assertEqual(final_state["schema_map_path"], "resume-test-profiled")
            self.assertEqual(final_state["run_id"], "resume-test")


if __name__ == "__main__":
    unittest.main()
