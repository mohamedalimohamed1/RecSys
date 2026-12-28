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
