# ResearchPath — Personalised Research Direction Recommender

**Academic project:** Personalised Research Direction and Thesis Topic Recommendation Using Semantic Embeddings and Hybrid Filtering

ResearchPath is a research-oriented recommendation system intended to help graduate students and early-stage researchers explore relevant **research directions** and **potential thesis topics**. The proposed system matches a researcher's documented background and interests with a literature-backed catalogue, then ranks and explains the suggestions.

> **Project status (6 December 2026):** Pilot dataset preparation completed. Recommendation-model experiments and thesis-suitability evaluation have **not** yet been conducted.

## Project overview

**Planned input:** academic background, technical skills, research interests, previous projects or publications, and optional preferences.

**Planned output:** a ranked list of research directions and potential thesis-topic suggestions, with matching explanations, relevant methods/skills, and links to supporting scientific publications.

**Planned approaches:** TF-IDF + cosine similarity (baseline), pretrained Sentence-BERT embeddings (semantic ranking), and a profile-aware hybrid ranking method. These methods will be compared in a separate development and evaluation phase.

## Dataset v1.0

The local pilot combines real records from [OAG-Bench](https://github.com/THUDM/oag-author-tagging) and [OpenAlex](https://openalex.org/). The normalized data are stored locally at `data/final/dataset_v1/` and are **not included in the Git repository**.

| Component | Records |
| --- | ---: |
| Researchers | 84 |
| Existing researcher-interest annotations | 252 |
| Automatically matched researcher–publication relationships | 84 |
| Unique publications | 164 |
| Proposed research directions | 11 |
| Machine-screened direction–publication relationships | 71 |
| Unresolved researcher–publication matches | 16 |
| Identity/metadata review records | 15 |

The snapshot includes original source references, a data dictionary, a quality report, and a provenance manifest. The agent-reported data-preparation verification passed **40 tests**, including integrity checks and reproducible offline rebuilding.

**Data interpretation:** Researcher–publication matches are automatic rather than independently verified. The 71 direction–publication associations are machine-screened candidates and include direct, background, off-topic, and insufficient-evidence statuses. OAG interests describe documented researcher interests; **they are not ground-truth judgments of future thesis suitability**. Missing academic skills or project details must not be fabricated.

## Components

- `src/researchpath/preparation/` contains normalization, catalogue construction, evidence screening and dataset consolidation. Legacy preparation imports remain available.
- `src/researchpath/recommendation/models/` separates shared ranking structures, TF-IDF, semantic and hybrid rankers. `researchpath.models` preserves the existing interface.
- `src/researchpath/evaluation/` contains ranking metrics and the complete-judgment safeguard.

## Repository layout

```text
ProjectReSys/
├── src/researchpath/       # Data processing and recommendation components
├── scripts/                # Data pipeline and command-line entry points
├── tests/                  # Automated tests
├── Reports/                # Academic project documents and interim report
├── data/                   # Local datasets and generated outputs (not committed)
├── agentGuide/             # Local coding-agent guidance (not committed)
└── README.md
```

Some newer files may exist in the local working tree before being committed to GitHub. The repository's public branch may therefore lag the local project.

## Run locally

Use Python 3.12 (the version used for the data-preparation work). From the repository root in **PowerShell**:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the base dependencies with `python -m pip install -r requirements.txt`. For optional semantic ranking, install `requirements-semantic.txt`; its model may require a separate download when first used.

```powershell
python -m unittest discover -s tests -v
```

The initial repository also includes a synthetic demo (`scripts/run_demo.py`). Its outputs are **software smoke tests, not scientific results from the real dataset**.

## Model-ready views

Build source-aware local views with `python scripts/prepare_model_data.py`. The command reads the frozen `data/final/dataset_v1/` and writes a new `data/model_ready/dataset_v1_task007/` directory; use `--output-dir` for another unused location. Optional `--user-profiles-json` accepts explicitly self-reported profiles; keep those inputs and outputs private.

`researchpath.recommendation.dataset_adapter.load_model_views()` loads the resulting profile and direction DataFrames without treating literal strings such as `NA` as missing. OAG interest annotations remain distinct from suitability judgments; do not use them as features when predicting those same labels. Missing OAG skills, background, projects and preferences remain blank. The existing hybrid ranker computes zero skill overlap for empty skills; that score is not an observation that the researcher lacks a skill. Direction-publication links remain unreviewed candidates in a separate table; `supporting_works` lists only machine-screened direct candidates without identity flags, explicitly marked unverified. Use `--dry-run` to validate without writing. No model is fitted or evaluated by this preparation command.

For the Task 008 lexical baseline, run `python scripts/recommend.py --profile-id <ID> --top-k 5` or provide a self-reported JSON object with `--profile-json <PATH>`. The command uses the local Task 007 views and can write JSON or CSV with `--output`; profile data may be private. Use `python scripts/run_task008_experiments.py --output-dir <unused-directory>` to reproduce the descriptive batch. Scores reflect lexical overlap, not suitability or independently judged relevance; zero-match rankings are explicitly marked. Publication candidates are machine-screened and unverified.

For semantic retrieval, install the optional dependencies from `requirements-semantic.txt` and run `python scripts/recommend.py --model semantic --profile-id <ID> --top-k 5`. The existing pretrained `sentence-transformers/all-MiniLM-L6-v2` encoder is used; the first run may need the model in the local Hugging Face cache. On this workstation, an isolated dependency installation is available in `.venv/task009_deps`; in PowerShell use `$env:PYTHONPATH = (Resolve-Path .venv/task009_deps).Path` before running the command. `python scripts/run_task009_experiments.py --output-dir <unused-directory>` reproduces the descriptive comparison. Semantic similarity does not establish relevance, model reasoning or thesis suitability. Inputs exceeding the encoder's maximum sequence length are truncated by the model.

The profile-aware hybrid uses the same optional encoder: `python scripts/recommend.py --model hybrid --profile-id <ID> --top-k 5`. It reports the provisional fixed-weight semantic, exact skill-tag and exact interest-tag contributions. Missing profile attributes retain the existing numeric zero but are explicitly marked unavailable; no weights are redistributed. Those zeros do not prove a person lacks a skill. `python scripts/run_task010_experiments.py --output-dir <unused-directory>` runs descriptive comparisons; there are no independently judged relevance labels for accuracy evaluation.

Task 011 adds a blinded annotation packet and a guarded quality-evaluation workflow; see [the evaluation protocol](docs/task011_evaluation_protocol.md) for private input schemas and commands. **Recommendation-quality evaluation is pending independent relevance judgments.** Existing model agreement and synthetic test metrics do not measure recommendation accuracy.

## Current and next phases

- **Completed:** source inspection, OAG-Bench/OpenAlex integration, normalization, direction-candidate construction, automated evidence screening, data-quality checks, and pilot dataset v1.0 freeze.
- **Next:** prepare model-ready researcher and direction representations, implement and compare TF-IDF, semantic, and hybrid recommendation pipelines, then investigate evaluation options.
- **Later:** enrich real researcher profiles and obtain defensible relevance judgments before claiming validated thesis-topic suitability.

No model training, fine-tuning, or research performance evaluation is claimed as completed in the dataset-preparation phase.

## Documentation and references

- Interim report: `Reports/RecSys_Interim_Report_2026-12-06.pdf` (when added locally)
- Dataset documentation: `data/final/dataset_v1/README.md`, `DATA_DICTIONARY.md`, `quality_report.json`, `dataset_manifest.json` (local only)
- [OAG-Bench author tagging](https://github.com/THUDM/oag-author-tagging)
- [OpenAlex API documentation](https://docs.openalex.org/)
- [Sentence-BERT](https://arxiv.org/abs/1908.10084)

**Scope note:** The project recommends *potential* research directions and thesis topics. It does not establish novelty, feasibility, or supervisor approval for a thesis proposal.

### OAG interest benchmark integration (Task 015)

Task 015 is a separate research-interest retrieval track using source publication titles and the fixed OAG interest vocabulary; it does not assess thesis suitability. See [integration policy](docs/task015_integration_policy.md) and [usage](docs/task015_oag_models_usage.md). Observed-positive annotations remain separate from inference and unmentioned interests are unjudged.
