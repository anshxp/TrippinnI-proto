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
        self.assertTrue({"select_table", "plan_table", "execute_table", "write_audit"} <= names)

    def test_unknown_handlers_are_rejected(self):
        handlers = self._handlers()
        handlers["unregistered"] = lambda state: {}
        with self.assertRaisesRegex(ValueError, "Unknown LangGraph node handlers"):
            build_workflow_graph(handlers)


if __name__ == "__main__":
    unittest.main()
