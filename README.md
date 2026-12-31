# ResearchPath

**Personalised Research Direction and Thesis Topic Recommendation Using Semantic Embeddings and Hybrid Filtering**

ResearchPath is a research prototype for helping graduate students and early-stage researchers explore possible research directions. It compares profile information—such as background, interests, skills, previous projects and preferences—with a catalogue of proposed directions. The system returns ranked suggestions, matching explanations and candidate scholarly publications for further review. It does not establish thesis novelty, feasibility, supervisor approval or individual suitability.

## Methods and capabilities

- **TF-IDF:** candidate-fitted unigram and bigram features with cosine similarity provide an interpretable lexical baseline.
- **Sentence-BERT:** a pretrained `sentence-transformers/all-MiniLM-L6-v2` encoder compares normalized text embeddings. The project did not fine-tune this encoder.
- **Hybrid filtering:** fixed provisional weights combine clipped semantic similarity (0.65), exact skill-tag overlap (0.25) and exact interest-tag overlap (0.10). Missing components contribute zero without implying that the user lacks a skill.

The command-line pipeline provides Top-K rankings, scores, component or term-based explanations, and machine-screened publication candidates. Direction–publication associations and automatic researcher–publication matches are unverified; they are not human relevance judgments. The implementation is a research prototype, not a deployed production service.

## Data and evaluation

The local ResearchPath application snapshot integrates OAG-Bench and OpenAlex records: **84 researcher name-key profiles, 164 publication records and 11 proposed research directions**. Name keys are not verified unique people. The public repository includes dataset manifests, aggregate metadata and synthetic demonstration records; it excludes researcher-linked research records and raw datasets because redistribution and privacy terms require further review. See the [dataset overview](data/final/dataset_v1/README.md) and [data dictionary](data/final/dataset_v1/DATA_DICTIONARY.md).

For quantitative evaluation, a **separate internal OAG research-interest benchmark** uses publication-title histories to rank 789 recorded interest labels for 5,909 usable name-key profiles. Its held-out set contains 883 profiles and 2,649 recorded positive annotations. The primary vocabulary-masked results are:

| Model | Observed-interest Recovery@5 |
|---|---:|
| TF-IDF | 0.1076 |
| Sentence-BERT | 0.1854 |
| Hybrid | 0.1854 |

Recovery measures the fraction of recorded positive interest annotations found among the Top-5 labels. Unannotated labels remain unjudged. Hybrid and Sentence-BERT had identical Top-5 results in this benchmark because independent skill and interest inputs were unavailable; this does not establish that hybrid features cannot help with richer profiles.

Additional exploratory comparisons examined a training-only popularity baseline, fuller publication histories and mean-pooled title embeddings. The follow-up reused a previously examined held-out cohort, so its results are not independent confirmation. Neither benchmark measures independently judged research-direction or thesis-topic suitability.

## Repository structure

| Path | Purpose |
|---|---|
| [src/researchpath/preparation](src/researchpath/preparation/) | Normalization, catalogue preparation, evidence screening and dataset consolidation |
| [src/researchpath/recommendation](src/researchpath/recommendation/) | Profile representations, models, ranking pipelines and evidence selection |
| [src/researchpath/benchmarks](src/researchpath/benchmarks/) | OAG benchmark construction, adapters and exploratory title representations |
| [src/researchpath/evaluation](src/researchpath/evaluation/) | Ranking evaluation, human-judgment safeguards and partial-label metrics |
| [scripts](scripts/) | Command-line preparation, demonstrations, experiments and validation |
| [tests](tests/) | Automated unit and integration tests, including synthetic fixtures |
| [data/sample](data/sample/) | Synthetic demonstration profiles, directions and judgments |

## Installation

Python 3.12 was used for the recorded experiments. From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The base dependencies include NumPy, pandas, scikit-learn and requests. For the optional semantic and hybrid models, install the additional dependencies:

```powershell
python -m pip install -r requirements-semantic.txt
```

Semantic inference also requires the pretrained model to be available locally or downloaded from its provider. The recorded benchmark used a pinned model revision; its configuration and offline workflow are described in the [model integration policy](docs/task015_integration_policy.md) and [usage instructions](docs/task015_oag_models_usage.md).

## Run the synthetic demonstration

The included sample data are constructed for software demonstrations; their profiles, directions, supporting-reference placeholders and relevance judgments are **not scientific findings**.

```powershell
python scripts/run_demo.py --model tfidf --profile P01 --top-k 5
python scripts/evaluate.py --top-k 3
```

The first command prints a lexical ranking. The second exercises the metric pipeline using synthetic judgments only. With the optional semantic dependencies and pretrained model available, `run_demo.py --model semantic` or `--model hybrid` exercises the other rankers. These commands do not reproduce the research benchmark.

For the source-aware application, `python scripts/prepare_model_data.py` builds model-ready views from the locally retained frozen dataset, and `python scripts/recommend.py --model tfidf --profile-id <PROFILE_ID>` ranks its directions. These commands require the corresponding local data, which are not included in the public checkout; user-supplied profile files may contain private information.

## Reproducibility and tests

The benchmark preparation, model-ranking, numerical-evaluation and exploratory-improvement scripts are under [scripts](scripts/). Their scientific protocols are documented in the [benchmark policy](docs/task014_benchmark_policy.md), [model policy](docs/task015_integration_policy.md), [evaluation policy](docs/task016_evaluation_policy.md) and [follow-up protocol](docs/task017_experimental_protocol.md). The public checkout does not contain the original source records, title histories, full rankings or historical experiment outputs. Reproducing those results requires authorized access to the same locally retained inputs, the pinned model, and matching configuration; the published synthetic data are insufficient.

Run the local test suite and pilot helper checks with:

```powershell
python -m unittest discover -s tests -v
python scripts/test_pilot.py
```

Some integration tests and historical validation utilities require the excluded local datasets and outputs; a public checkout alone cannot run every data-dependent check. The research-data manifests record hashes of the original local artifacts. Git line-ending conversion can change file bytes and invalidate those historical hashes on a different checkout configuration, even if text appears unchanged; preserve original artifacts when verifying provenance.

## Deliverables

- [Final academic report](<Reports/RecSys_Final_Report(Mohamed Ali).pdf>)
- [Final presentation](Reports/ResearchPath_RecSys_Final_Presentation.pptx)

## Limitations

The benchmark contains partially observed positive annotations, not a fully judged candidate pool. Name-key identity uniqueness, exact source-release provenance and pretrained-model exposure are not fully verified. Researcher profiles often lack skills, projects and preferences; publication evidence is machine-screened and unreviewed. No independent human researcher–direction relevance judgments establish thesis-topic suitability or real graduate-student outcomes. Further evaluation requires authorized profiles, independent judgments and a review of source rights.
