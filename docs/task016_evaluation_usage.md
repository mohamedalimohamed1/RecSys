# Task 016 OAG partial-label evaluation

This evaluates saved Task 015 rankings, not the 11-direction thesis-suitability recommender. The predeclared primary setting is held-out / masked; original titles are sensitivity data, and validation remains a development diagnostic. See `docs/task016_evaluation_policy.md` for all assumptions and subgroup and example selection rules.

Run into an unused Git-ignored output directory:

```powershell
python scripts/run_task016_oag_evaluation.py --output-dir outputs/task016_oag_evaluation_new
python scripts/complete_task016_report.py --output-dir outputs/task016_oag_evaluation_new
python scripts/validate_task016_oag_evaluation.py --output-dir outputs/task016_oag_evaluation_new
```

Use `python scripts/run_task016_oag_evaluation.py --validate-only` to validate all 12 saved ranking sets and source references without calculating metrics. No command downloads data or invokes model inference. Compare the deterministic output file hashes of two independent runs for reproduction; do not compare generated directories by name or move reference data into model inputs.

`primary_recovery_metrics.csv` holds observed-interest recovery and hit-rate aggregates; `annotation_proxy_metrics.csv` holds binary proxy scores; `per_profile_metrics.csv` holds pseudonymous per-key inputs to paired analysis. The `analysis/` tables contain paired representation sensitivity, fixed truncation groups, recovered-label and recommended-candidate frequencies, and reproducibly selected cases. `figures/` contains plots of the saved values. All unannotated candidates remain unjudged; proxy zero gain is a scoring convention, not a human relevance label. Source keys are not verified unique people, and bootstrap resampling of keys is approximate. Do not generalize these results to thesis-topic suitability.

To reproduce the fully documented final deliverable, run the evaluator and report-completion commands independently for two unused directories. After running the test commands, call `scripts/record_task016_verification.py` with both directories and the actual test counts, then call `scripts/record_task016_model_provenance.py` with the same directories. Both commands verify the two result trees agree and update their manifests. The primary experiment remains held-out/masked regardless of sensitivity results.
