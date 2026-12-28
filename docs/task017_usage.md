# Task 017 controlled improvement study

The fixed design is in `docs/task017_experimental_protocol.md`. It uses Task 014 retained source-title records, Task 015 historical full rankings, and Task 016 partial-label evaluation semantics. Held-out keys were examined previously, so all Task 017 held-out comparisons are exploratory follow-ups.

The pretrained model must already be cached; no data or model download is needed. Use an unused Git-ignored output directory:

```powershell
$env:PYTHONPATH = (Resolve-Path .venv/task009_deps).Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python scripts/run_task017_improvements.py --stage validation --output-dir outputs/task017_new
python scripts/run_task017_improvements.py --stage freeze --output-dir outputs/task017_new
python scripts/run_task017_improvements.py --stage heldout --output-dir outputs/task017_new
python scripts/report_task017_improvements.py --study-dir outputs/task017_new --output-dir outputs/task017_new
```

A bounded pre-freeze smoke run can use `--stage validation --smoke-profiles 4` in a separate unused output directory; it is explicitly incomplete and cannot be frozen. The full validation output, sources, protocol and implementation are hashed at freeze and verified before held-out processing. Inference accesses training references only for popularity, and reads evaluation references after writing the four ranking files for both representations.

Each new `*_full.npz` stores `profile_ids`, `candidate_ids`, `candidate_index` and `scores`; candidate IDs are found by indexing `candidate_ids` with `candidate_index[profile, rank]`. `selected_title_provenance.csv.gz` maps the shared semantic/matched-TF-IDF selection back to source title positions and hashes. Full-history TF-IDF uses all Task 014 retained title rows; selected-title TF-IDF and mean-pooled semantic ranking use the same at-most-12 selected title positions. Existing historical outputs are referenced by hash and not rewritten.

The report can be independently regenerated from saved rankings without model inference by choosing an unused report destination:

```powershell
python scripts/report_task017_improvements.py --study-dir outputs/task017_new --output-dir outputs/task017_report_repeat
```

Do not interpret proxy scores as fully judged precision or thesis-suitability measures; unannotated interests are unjudged, and profile-key bootstrap intervals do not establish independent-person generalization. Timings have different scopes and are descriptive rather than controlled hardware benchmarks.

Run `python scripts/validate_task017_improvements.py` after producing the report. It checks the frozen configuration, source hashes, full rankings and metrics, train-only popularity counts, title provenance, cross-split title controls, and sampled full TF-IDF rankings against the existing ranker.
