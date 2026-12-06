# ResearchPath: OpenAlex + OAG-Bench integration pilot

**Status: scripts and tests, not a downloaded merged dataset.** The full OAG-Bench files are on your Windows computer. Run this script there to retrieve genuine OpenAlex metadata and generate a documented pilot join.

## Goals

1. Sample 25 real **OAG-Bench author–publication pairs** from `t_author_paper.json`.
2. Search OpenAlex for those publication titles. Save raw JSON responses.
3. **Auto-join only** when title similarity is at least 0.975 and a matching author name scores at least 0.90; reject ambiguous/retracted matches. These thresholds are conservative heuristics, **not verified error rates**. Review all accepted links before a final dataset release.
4. Independently download 10 recent works (2020 onward) for each of three research queries. Those papers are *candidate evidence*, not confirmed topics or relevance labels.
5. Produce machine-readable CSVs and an inspection report.

## 1. Put script inside your project

Copy `openalex_integration_pilot.py` into `ProjectReSys/scripts/`. Original OAG files stay at:

```text
ProjectReSys/
  data/collected/raw_data/t_author_paper.json
  data/collected/raw_data/t_author_interest.json
  scripts/openalex_integration_pilot.py
```

Python 3.10+ is sufficient; no additional packages are required.

## 2. API key (optional for a basic pilot)

OpenAlex permits basic requests without an API key, but a free key increases usage limits and allows more substantial collection. Register at https://openalex.org/ and look in **Settings -> API key**. In PowerShell, for the current terminal only:

```powershell
$env:OPENALEX_API_KEY="PASTE_YOUR_KEY_HERE"
```

**Never commit, screenshot, or share your actual API key.** The script uses the key via an authorization header and does not write it to files.

Documentation: https://help.openalex.org/api/authentication/

## 3. Run from the project root (PowerShell)

```powershell
python scripts/openalex_integration_pilot.py --data-dir data/collected/raw_data --output data/collected/openalex_pilot --oag-count 25 --per-topic 10
```

You can first test OpenAlex alone without local OAG files:

```powershell
python scripts/openalex_integration_pilot.py --skip-oag --output data/collected/openalex_pilot --per-topic 5
```

Cached successful responses are reused on repeat runs. To generate the report again without API requests:

```powershell
python scripts/openalex_integration_pilot.py --inspect-only --output data/collected/openalex_pilot
```

For a larger sample later, use `--oag-count 100 --per-topic 20` only after checking pilot quality and API usage.

## Outputs and meaning

| File | What it contains | Status |
| --- | --- | --- |
| `raw_openalex_responses/*.json` | Exact API responses, cached for provenance | Raw source |
| `request_manifest.csv` | Every query, status and result count | Audit trail |
| `oag_openalex_match_audit.csv` | Original OAG author/title, candidate work, similarity scores, decision | Review required |
| `oag_openalex_accepted_joins.csv` | Only high-confidence OAG–OpenAlex links | Provisional auto-joins |
| `openalex_matched_works.csv` | Metadata for accepted matched works | Enriched source records |
| `openalex_recent_candidate_works.csv` | Recent publications from three search queries | Unvalidated candidates, **not direction labels** |
| `inspection_report.json` | Counts, abstract availability and limitations | Dataset-quality report |

## Important constraints

- **Do not automatically turn OAG interests into thesis suitability labels.** These represent existing scholars' research interests.
- **Do not automatically label publication-query hits as verified research directions.** Manual curation is still required for the catalogue.
- A match by title and author is only a strong candidate, especially when the OAG file has no DOI or year. Manually inspect questionable or ambiguous matches.
- Scholar names are insufficient alone for author identity disambiguation. Use work identifiers and corroborating metadata.
- Do not feed a scholar's OAG target interest labels into a model evaluated on those same labels.
- API requests consume OpenAlex allowance; the script handles 429 retries and slows requests to be considerate.
- This pilot does **not** download OpenAlex's whole database and does not need to.

## Share the results for review

Upload these four files after the run: `inspection_report.json`, `oag_openalex_match_audit.csv`, `oag_openalex_accepted_joins.csv`, and `openalex_recent_candidate_works.csv`. We can then decide which additional research directions to curate and which fields to obtain from other sources.

## Test without network

```powershell
python -m unittest discover -s scripts -p test_pilot.py -v
```

If the tests are instead copied to the project root, run `python -m unittest -v test_pilot`.

## Git guidance

Keep raw downloaded metadata under `data/collected/`, and add it to `.gitignore` if you do not intend to version large external datasets:

```gitignore
data/collected/raw_data/
data/collected/openalex_pilot/raw_openalex_responses/
.env
```

You can version the scripts, quality reports, and a small documented metadata sample if license conditions allow it.
