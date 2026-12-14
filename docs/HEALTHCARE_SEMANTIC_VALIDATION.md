# Healthcare semantic validation base

quality.healthcare_semantic.HealthcareSemanticValidator adds narrow, deterministic semantic checks for MIMIC-style tables.

## Rules
- Validate ICD code lexical format against the accompanying ICD version (9 or 10).
- Report unsupported or malformed ICD versions and malformed code strings.
- Check that length-of-stay (los) values are nonnegative.

## Non-goals
- Does not verify that a code exists in an authoritative ICD release.
- Does not infer clinical meaning, diagnosis validity, or code-version applicability by encounter date.
- Does not impute missing codes or versions.
- Does not impose age, vital-sign, laboratory, or other clinical reference ranges.
- Missing code/version pairs are reported as coverage statistics, not automatically treated as invalid.
- ICD patterns are deliberately broad and must be checked against the exact MIMIC-IV release and codebook before being treated as exhaustive.

All findings are observational and retain row indices and rule metadata.
