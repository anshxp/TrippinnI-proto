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
- Temporal checks establish ordering only when both values parse; they do not establish that either timestamp is clinically correct or that a missing timestamp is invalid.
- Missing code/version pairs are reported as coverage statistics, not automatically treated as invalid.
- ICD patterns are deliberately broad and must be checked against the exact MIMIC-IV release and codebook before being treated as exhaustive.

All findings are observational and retain row indices and rule metadata.


## Cross-table validation mode

The existing CrossTableIntegrityDetector now exposes allow_fuzzy_matches. Set it to false for strict exact/canonical FK-to-PK validation. This is the appropriate mode when measuring source-data referential integrity: approximate string matches must not silently convert a malformed identifier into a valid relationship. The default remains true for backward compatibility with existing workflows; callers must opt into strict mode explicitly.
