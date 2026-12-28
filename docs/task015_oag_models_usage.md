# Task 015 — OAG interest ranking usage

The experiment is a distinct interest-retrieval track, not the thesis-direction recommender. To use the existing locally installed semantic dependencies and cached pinned model without network access:

```powershell
$env:PYTHONPATH = (Resolve-Path .venv/task009_deps).Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python scripts/run_task015_oag_models.py --benchmark-dir data/benchmarks/oag_interest_v1 --output-dir outputs/task015_oag_models_v1
python scripts/validate_task015_oag_models.py --benchmark-dir data/benchmarks/oag_interest_v1 --output-dir outputs/task015_oag_models_v1
```

Select an unused output directory; existing output directories are never overwritten. A separate `--smoke-profiles N` option produces explicitly incomplete smoke-only artifacts, unsuitable for assessment. The default full run processes validation first and heldout second, each with masked and original-title representations. No reference annotations are loaded.

For each `split/representation/model_full.npz`, load with `numpy.load(path, allow_pickle=False)`. `profile_ids` and `candidate_ids` are stable canonical arrays. For profile index `i` and rank column `j`, the interest ID is `candidate_ids[candidate_index[i,j]]`, its score is `scores[i,j]`, and its rank is `j+1`. Hybrid also stores `semantic_component`, its nonnegative clipped similarity; skill and interest components are zero and unavailable, not verified mismatches. Top-3 and Top-5 CSVs are saved separately and independently validated as exact full-ranking prefixes. Map IDs to real labels using Task 014 `candidate_interests.csv`.

Task 016 can separately call `researchpath.benchmarks.oag_interest_references.load_observed_interest_references(benchmark_dir)`. This is an explicit evaluation-only interface; missing interests are unjudged. Never use those positives to construct or tune model inputs, and do not apply complete-pool evaluation as if unknowns were negatives.

The shared tokenizer-offset prefix applies identically to the three rankers within each representation, but the source publication history can be truncated. The source titles were sorted alphabetically by Task 014, not temporally; prefixes can repeatedly privilege early positions. Masked and original-title representations must be analyzed separately. All prior source-data, person-identity, pretrained-exposure, partial-label and thesis-suitability limitations remain.

Optional tokenizer-only training-cohort diagnostics can be reproduced with `python scripts/analyze_task015_training_lengths.py --output-dir <unused-diagnostics-directory>`. It never ranks training profiles or loads their annotations. `python scripts/finalize_task015_oag_models.py` checks and records saved output integrity, creates the derived budgeted-profile artifacts, and verifies prior task output hashes.

After finalization, `python scripts/analyze_task015_lexical.py` writes per-profile exact candidate-vocabulary feature matches and zero-match flags into each partition directory, and adds their hashes to the experiment manifest. It requires unused lexical-output paths and does not access reference annotations.
