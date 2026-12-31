# Task 011: independent relevance evaluation

Recommendation-quality evaluation is pending independently collected, blinded human judgments. The existing OAG annotations, publication-evidence statuses, model scores and synthetic sample qrels are not researcher–direction relevance labels. Do not use them as substitutes. The existing 84 OAG profiles are sparse behavioral inputs, not a recruited cohort.

## Prepare an annotation packet

Obtain authorized, pseudonymous, explicitly supplied profile objects using the existing fields `profile_id`, `background`, `interests`, `skills`, `previous_projects`, and `preferences`. Missing attributes remain blank. A JSON array of these objects is the input; do not add names, emails or other unnecessary identifiers. Constructed scenarios must be labeled as such and cannot be presented as recruited people. Store all profiles and judgments locally.

```powershell
python scripts/prepare_evaluation_packet.py --profiles-json <private-profiles.json> --output-dir data/evaluation/task011/packet --seed 11011
```

The packet contains a fixed direction snapshot, documented profile fields, seeded randomized assignments, a blank judgment template, a rubric, guidelines and file hashes. Give annotators the assignments, rubric and guidelines without rankings, model names, model scores or model-generated explanations. The packet contains sensitive data and is ignored by Git. The template has one blank row per pair; add separate rows for additional independent annotators. Each completed row requires an annotator ID, rubric version, and either an integer 0–3 with `unable_to_judge=false`, or a blank grade with `unable_to_judge=true`.

## Review and resolve

Keep all raw annotations. Blank rows are uncompleted and never grade 0. A single observed judgment is accepted with a single-annotator warning in the resolution provenance; two or more independent annotators are preferred. Identical grades are resolved by unanimity. Disagreement or any unable-to-judge entry remains unresolved unless a human adjudicator supplies a separate CSV with `profile_id,direction_id,relevance,adjudicator_id,rationale`. An adjudication requires at least one raw judgment. Raw judgments are not replaced or averaged. Only profiles with all fixed directions resolved are evaluated; excluded profiles and reasons appear in the coverage report.

Provide an attestation JSON with nonempty `cohort_id`, `profile_provenance`, and `judgment_provenance`; set `cohort_type` to `consenting_researchers` or `constructed_scenarios`; and explicitly set `independent_human_judgments`, `blind_to_model_outputs`, and `consent_or_authorized_scenario_use` to `true`. These are operator attestations, not facts verified by software. Do not claim synthetic test ratings are human judgments.

```powershell
$env:PYTHONPATH = (Resolve-Path .venv/task009_deps).Path
python scripts/run_task011_evaluation.py --packet data/evaluation/task011/packet --judgments <private-judgments.csv> --attestation <private-attestation.json> --output-dir data/evaluation/task011/results
```

Add `--adjudications <private-adjudications.csv>` only if appropriate. Input and output paths must be distinct and the output directory must not already exist. Quality metrics are generated only for complete profiles after validation. The current run has no submitted cohort or judgments and produces no quality-result tables.

## Metric and comparison policy

Each existing model ranks all 11 fixed directions for the same included profile and judged candidate pool. Reuse `evaluate_topk`: NDCG uses grades 0–3; Precision and Recall count grades at least 2 as relevant; compute each at K=3 and K=5 per profile, then macro-average. With no positive items, recall is 0; with zero ideal gain, NDCG is 0 under the existing convention. Record such cases in interpretation. Pairwise mean differences are descriptive; no significance claim is made. Keep hybrid weights fixed at 0.65/0.25/0.10 and never tune on the final evaluation cohort. The software's attestation checks do not establish genuine independence, participant consent or annotation quality.

The independent behavioral report uses existing Task 008–010 outputs. Ranking overlap, raw score distributions and timings describe behavior and must not be presented as recommendation accuracy. Timing scopes and cache conditions differ, so those numbers are not a controlled speed benchmark.
