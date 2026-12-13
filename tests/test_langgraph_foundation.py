"""Tests for the LangGraph orchestration foundation."""
from __future__ import annotations

import unittest

try:
    from langgraph.checkpoint.memory import InMemorySaver
    from orchestration.langgraph_base import (
        REQUIRED_NODE_NAMES,
        build_workflow_graph,
    )
except ImportError:  # Keep the test suite importable before optional deps install.
    InMemorySaver = None
    REQUIRED_NODE_NAMES = ()
    build_workflow_graph = None


@unittest.skipIf(build_workflow_graph is None, "LangGraph dependency is not installed")
class LangGraphFoundationTests(unittest.TestCase):
    def _handlers(self):
        def handler(state):
            return {}

        return {name: handler for name in REQUIRED_NODE_NAMES}

    def test_graph_requires_all_application_handlers(self):
        with self.assertRaisesRegex(ValueError, "Missing LangGraph node handlers"):
            build_workflow_graph({})

    def test_graph_compiles_with_injected_handlers(self):
        graph = build_workflow_graph(
            self._handlers(),
            checkpointer=InMemorySaver(),
        )
        self.assertIsNotNone(graph.get_graph())
        node_names = set(graph.get_graph().nodes)
        self.assertIn("plan_table", node_names)
        self.assertIn("execute_table", node_names)
        self.assertIn("write_audit", node_names)

    def test_unknown_handlers_are_rejected(self):
        handlers = self._handlers()
        handlers["run_arbitrary_code"] = lambda state: {}
        with self.assertRaisesRegex(ValueError, "Unknown LangGraph node handlers"):
            build_workflow_graph(handlers)


if __name__ == "__main__":
    unittest.main()
