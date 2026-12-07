from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from llm_guided.prompts import build_prompt
from llm_guided.providers import ProviderRouter

TASKS=("schema","quality","methods","execution")

class LLMGuidedPipeline:
    """Runs four independent LLM stages for one profiled file."""
    def __init__(self, provider=None):
        self.provider=provider or ProviderRouter()

    @staticmethod
    def _parse_json(raw: str, task: str) -> dict[str, Any]:
        try: result=json.loads(raw)
        except json.JSONDecodeError as exc: raise ValueError(f"Invalid JSON for {task}: {exc}") from exc
        if not isinstance(result,dict) or result.get("task") != task:
            raise ValueError(f"LLM output does not match task contract: {task}")
        return result

    def analyze_file(self, profile_report: dict, output_dir: str | Path,
                     schema_map: dict | None = None,
                     relationship_evidence: list[dict] | None = None) -> dict:
        table=profile_report.get("dataset",{}).get("table_name")
        if not table: raise ValueError("Profile report missing dataset.table_name")
        evidence={"report_version":profile_report.get("report_version"),
            "dataset":profile_report.get("dataset",{}),"columns":profile_report.get("columns",{}),
            "keys":profile_report.get("keys",{}),"summary":profile_report.get("summary",{})}
        if schema_map:
            # The global map is intentionally minimal: file names and columns only.
            evidence["dataset_schema_map"] = schema_map
        if relationship_evidence:
            evidence["cross_file_key_evidence"] = relationship_evidence
        results={}
        for task in TASKS:
            prompt = build_prompt(task, table, evidence)
            if hasattr(self.provider, "generate_json_validated"):
                raw = self.provider.generate_json_validated(prompt, expected_task=task)
            else:
                # Preserve compatibility with injected test providers/custom adapters.
                raw = self.provider.generate_json(prompt)
            results[task] = self._parse_json(raw, task)
        artifact={"analysis_version":"1.0","table":table,
            "source_profile_version":profile_report.get("report_version"),
            "llm_role":"analysis_and_recommendation_only","execution_performed":False,"tasks":results}
        destination=Path(output_dir); destination.mkdir(parents=True,exist_ok=True)
        path=destination/f"{table}_llm_guidance.json"; temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps(artifact,indent=2,ensure_ascii=False),encoding="utf-8")
        temp.replace(path)
        return artifact
