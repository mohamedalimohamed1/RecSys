# ResearchPath — Research Direction Recommender (Development Starter)

**Project:** Personalised Research Direction and Thesis Topic Recommendation Using Semantic Embeddings and Hybrid Filtering.

## What this starter actually does
- Loads structured researcher profiles and research-direction records.
- Computes TF-IDF + cosine-similarity rankings (baseline).
- Optionally runs sentence-embedding retrieval and a profile-aware hybrid reranker.
- Computes NDCG@K, Precision@K, and Recall@K **only when the candidate pool has complete judgments**.
- Includes an optional OpenAlex publication-metadata pilot extractor.
- Includes tests and **synthetic demonstration data**.

It does **not** yet recommend verified thesis topics, have an evaluated real dataset, or constitute experimental evidence.

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the first baseline

```bash
python scripts/run_demo.py --model tfidf --profile P01 --top-k 5
python scripts/evaluate.py --top-k 3
python -m unittest discover -s tests -v
```

**WARNING: all profiles and judgments shipped with this starter are synthetic.** The metrics printed by the example are sanity checks for software only.

## Optional semantic and hybrid versions

```bash
pip install -r requirements-semantic.txt
python scripts/run_demo.py --model semantic --profile P01
python scripts/run_demo.py --model hybrid --profile P01
python scripts/evaluate.py --include-semantic --top-k 3
```

The model is downloaded on first use and may require internet access. Hybrid weights in `models.py` are illustrative defaults, not learned parameters or validated results.

## Optional OpenAlex pilot (not the selected final dataset)

Create a free API key if OpenAlex requires it for your usage; never commit a key to GitHub. In PowerShell:

```powershell
$env:OPENALEX_API_KEY="YOUR_KEY"
python scripts/fetch_openalex.py --query "explainable ai network intrusion detection" --max-records 20
```

OpenAlex works metadata will be saved into `data/collected/openalex_pilot.csv`, excluded from Git by default. The script does **not** generate direction candidates or relevance labels and does not decide that OpenAlex is the final dataset.

References: https://help.openalex.org/api/ ; https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html

## Recommended work order

1. Decide the recommendation **item**: curated research direction (main task) versus potential thesis topic (supporting evidence only).
2. Audit available data: OpenAlex / RecSOI / Scholar Inbox (paper feedback is a different task).
3. Create and verify 40–60 real direction records with paper sources, plus 12–20 consent-based or clearly constructed profiles.
4. Obtain blinded relevance labels (0–3); document annotator instructions and pool construction.
5. Train/evaluate TF-IDF and semantic ranker on identical candidate pools.
6. Tune hybrid weights **only on validation profiles**, then evaluate on held-out profiles.
7. Analyse metric differences, ablations, cold-start limitations and individual examples.
8. Build a lightweight UI and generate an honest report including dataset and limitations.

## Repo organisation

```
data/sample/             synthetic example tables only
src/researchpath/data.py     validation and feature generation
src/researchpath/models.py   TF-IDF, semantic retrieval, hybrid reranking
src/researchpath/evaluation.py  top-K metrics with complete-judgment guard
scripts/run_demo.py       single-profile recommendation
scripts/evaluate.py       baseline metrics smoke test
scripts/fetch_openalex.py optional live scholarly metadata pilot
tests/                   basic correctness checks
```

## Development note for the course

The project brief requires a baseline comparison, improvements, and evaluation. Reserve final-report claims until real data and judged relevance are available. A working synthetic demo is not an intermediate result in itself. GitHub should include code changes and a reproducible run log. The intermediate report deadline in the course file is 2 December 2026.
