"""Four bounded prompt stages."""
import json

BASE = """You are an EHR data-quality and preprocessing analyst.
Use only supplied profiling evidence. Do not invent clinical meaning, units, constraints,
keys or relationships. Separate observed facts from hypotheses. Never recommend reconstructing
missing identifiers or timestamps. Treat identifier and event-time columns as protected.
Return valid JSON only. Do not include markdown fences.
CURRENT TABLE: {table}
EVIDENCE JSON:
{evidence}
"""

PROMPTS = {
"schema": BASE + """TASK 1 — SCHEMA AND SEMANTIC CLASSIFICATION.
Classify each column. Return {"task":"schema","columns":[{"column":"","physical_dtype_assessment":"valid|inconsistent|uncertain","semantic_type":"identifier|datetime|numeric_continuous|numeric_discrete|binary|categorical_nominal|categorical_ordinal|text|code|boolean|unknown","semantic_role":"","confidence":0.0,"protected":false,"rationale":""}],"uncertainties":[]}.""",
"quality": BASE + """TASK 2 — DATA QUALITY ASSESSMENT.
Report evidenced missingness, representation inconsistency, invalid types, defensible plausibility issues, duplicate signals and cross-field/table concerns. Do not infer MCAR/MAR/MNAR from summaries. Return {"task":"quality","issues":[{"issue_id":"","columns":[],"issue_type":"","evidence":"","scope":"profile","severity":"","confidence":0.0,"recommended_action":"","requires_human_review":true}],"limitations":[]}.""",
"methods": BASE + """TASK 3 — PREPROCESSING METHOD CANDIDATES.
Recommend a small ranked candidate set only for actionable issues. Include rule-based, ML or DL only when justified. Never impute protected identifiers/timestamps or drop data to improve scores. Return {"task":"methods","candidates":[{"issue_id":"","method_id":"","method_family":"rule_based|ml|dl","target_columns":[],"prerequisites":[],"rationale":"","risks":[],"expected_cost":"low|medium|high","validation_metrics":[],"requires_masked_validation":true,"eligibility_conditions":[]}],"no_candidate_reason":[]}.""",
"execution": BASE + """TASK 4 — EXECUTION CONSTRAINTS AND VALIDATION PLAN.
Do not execute transformations or choose a winner. Define protected columns, operation order, leakage controls, train/validation/test split, metrics, distribution and subgroup checks, stop conditions and no-change option. Return {"task":"execution","protected_columns":[],"ordered_steps":[],"validation_plan":{},"stop_conditions":[],"no_change_allowed":true}."""
}

def build_prompt(task: str, table: str, evidence: dict) -> str:
    if task not in PROMPTS: raise ValueError(f"Unknown prompt task: {task}")
    # Replace only the two explicit placeholders. str.format() would interpret
    # the literal JSON braces in each task contract as format fields.
    prompt = PROMPTS[task].replace("{table}", str(table))
    prompt = prompt.replace(
        "{evidence}",
        json.dumps(evidence, ensure_ascii=False, separators=(",", ":"), default=str),
    )
    return prompt
