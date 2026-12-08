from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llm_guided.prompts import build_prompt
from llm_guided.providers import ProviderRouter

TASKS = ("schema", "quality", "methods", "execution")
CACHE_VERSION = "2"


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class LLMGuidedPipeline:
    """Runs four independent LLM stages with validated task checkpoints."""

    def __init__(self, provider=None):
        self.provider = provider or ProviderRouter(preferred_provider=os.getenv("TRIPPINNI_LLM_GUIDED_PROVIDER", "gemini"))

    @staticmethod
    def _parse_json(raw: str, task: str) -> dict[str, Any]:
        try:
            result = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON for {task}: {exc}") from exc
        if not isinstance(result, dict) or result.get("task") != task:
            raise ValueError(f"LLM output does not match task contract: {task}")
        return result

    @staticmethod
    def _atomic_json(path: Path, value: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        temporary.replace(path)

    @staticmethod
    def _append_audit(path: Path, event: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **event,
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def _model_fingerprint(self) -> dict[str, str]:
        return {
            "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            "groq_model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            "cache_version": CACHE_VERSION,
        }

    def analyze_file(
        self,
        profile_report: dict,
        output_dir: str | Path,
        schema_map: dict | None = None,
        relationship_evidence: list[dict] | None = None,
    ) -> dict:
        table = profile_report.get("dataset", {}).get("table_name")
        if not table:
            raise ValueError("Profile report missing dataset.table_name")

        evidence = {
            "report_version": profile_report.get("report_version"),
            "dataset": profile_report.get("dataset", {}),
            "columns": profile_report.get("columns", {}),
            "keys": profile_report.get("keys", {}),
            "summary": profile_report.get("summary", {}),
        }
        if schema_map:
            evidence["dataset_schema_map"] = schema_map
        if relationship_evidence:
            evidence["cross_file_key_evidence"] = relationship_evidence

        destination = Path(output_dir)
        cache_dir = destination / ".llm_cache" / table
        audit_path = destination / "audit" / f"{table}_llm_audit.jsonl"
        guidance_path = destination / f"{table}_llm_guidance.json"
        results: dict[str, dict[str, Any]] = {}
        provider_event_cursor = 0
        model_fingerprint = self._model_fingerprint()

        for task in TASKS:
            prompt = build_prompt(task, table, evidence)
            cache_key = _canonical_hash({
                "task": task,
                "prompt": prompt,
                "models": model_fingerprint,
            })
            cache_path = cache_dir / f"{task}.json"

            cached = None
            if cache_path.exists():
                try:
                    candidate = json.loads(cache_path.read_text(encoding="utf-8"))
                    if isinstance(candidate, dict) and candidate.get("cache_key") == cache_key:
                        cached = self._parse_json(
                            json.dumps(candidate.get("result"), ensure_ascii=False), task
                        )
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    cached = None

            if cached is not None:
                results[task] = cached
                self._append_audit(audit_path, {
                    "table": table, "task": task, "status": "cache_hit",
                    "cache_key": cache_key,
                })
                continue

            self._append_audit(audit_path, {
                "table": table, "task": task, "status": "started",
                "cache_key": cache_key,
            })
            try:
                if hasattr(self.provider, "generate_json_validated"):
                    raw = self.provider.generate_json_validated(prompt, expected_task=task)
                else:
                    raw = self.provider.generate_json(prompt)
                parsed = self._parse_json(raw, task)

                self._atomic_json(cache_path, {
                    "cache_version": CACHE_VERSION,
                    "cache_key": cache_key,
                    "table": table,
                    "task": task,
                    "result": parsed,
                })
                results[task] = parsed

                provider_events = getattr(self.provider, "events", []) or []
                new_events = provider_events[provider_event_cursor:]
                provider_event_cursor = len(provider_events)
                for provider_event in new_events:
                    self._append_audit(audit_path, {
                        "table": table, "task": task, **provider_event,
                    })
                self._append_audit(audit_path, {
                    "table": table, "task": task, "status": "success",
                    "provider": getattr(self.provider, "last_provider", None),
                    "cache_key": cache_key,
                })
            except Exception as exc:
                provider_events = getattr(self.provider, "events", []) or []
                new_events = provider_events[provider_event_cursor:]
                provider_event_cursor = len(provider_events)
                for provider_event in new_events:
                    self._append_audit(audit_path, {
                        "table": table, "task": task, **provider_event,
                    })
                self._append_audit(audit_path, {
                    "table": table, "task": task, "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "cache_key": cache_key,
                })
                raise

        artifact = {
            "analysis_version": "2.0",
            "table": table,
            "source_profile_version": profile_report.get("report_version"),
            "llm_role": "analysis_and_recommendation_only",
            "execution_performed": False,
            "cache_version": CACHE_VERSION,
            "models": model_fingerprint,
            "tasks": results,
        }
        self._atomic_json(guidance_path, artifact)
        self._append_audit(audit_path, {
            "table": table, "status": "file_guidance_complete",
            "tasks_completed": list(results),
            "guidance_report": str(guidance_path),
        })
        return artifact
