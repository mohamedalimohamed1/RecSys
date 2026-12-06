#!/usr/bin/env python3
"""Small, provenance-aware OAG-Bench -> OpenAlex integration pilot.

Python 3.10+. Uses the Python standard library only.
Never treats topic-search hits as ground-truth direction labels.
Only high-confidence title AND author matches are automatically joined.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from urllib.error import HTTPError, URLError
from http.client import RemoteDisconnected, IncompleteRead
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE_URL = "https://api.openalex.org/works"
TOPIC_QUERIES = [
    "explainable artificial intelligence network intrusion detection",
    "federated learning cybersecurity",
    "multimodal remote sensing image fusion",
]


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def norm(value):
    s = unicodedata.normalize("NFKD", str(value or ""))
    s = "".join(x for x in s if not unicodedata.combining(x))
    return re.sub(r"[^a-z0-9]+", " ", s.casefold()).strip()


def title_score(a, b):
    aa, bb = norm(a), norm(b)
    return SequenceMatcher(None, aa, bb).ratio() if aa and bb else 0.0


def author_similarity(oag_name, authorships):
    names = []
    for entry in authorships or []:
        if not isinstance(entry, dict):
            continue
        names.extend([entry.get("raw_author_name", ""), (entry.get("author") or {}).get("display_name", "")])
    q = norm(oag_name)
    return max((SequenceMatcher(None, q, norm(x)).ratio() for x in names if norm(x)), default=0.0)


def unroll_abstract(index):
    """Reconstruct available OpenAlex inverted-index abstract without hallucinating gaps."""
    if not isinstance(index, dict):
        return ""
    slots = {}
    for word, positions in index.items():
        if isinstance(positions, list):
            for pos in positions:
                if isinstance(pos, int) and 0 <= pos < 100000:
                    slots[pos] = word
    if not slots:
        return ""
    return " ".join(slots.get(i, "") for i in range(max(slots) + 1)).strip()


def slim_work(record):
    authors = [
        ((a.get("author") or {}).get("display_name") or a.get("raw_author_name") or "")
        for a in record.get("authorships", [])
        if isinstance(a, dict)
    ]
    topics = [t.get("display_name", "") for t in record.get("topics", []) if isinstance(t, dict)]
    primary_topic = record.get("primary_topic") or {}
    abstract = unroll_abstract(record.get("abstract_inverted_index"))
    source = (record.get("primary_location") or {}).get("source") or {}
    return {
        "openalex_id": record.get("id", ""),
        "doi": record.get("doi") or "",
        "title": record.get("title") or record.get("display_name") or "",
        "year": record.get("publication_year") or "",
        "date": record.get("publication_date") or "",
        "abstract": abstract,
        "has_abstract": int(bool(abstract)),
        "authors_json": json.dumps(authors, ensure_ascii=False),
        "topics_json": json.dumps(topics, ensure_ascii=False),
        "primary_topic": primary_topic.get("display_name", ""),
        "venue": source.get("display_name", ""),
        "is_retracted": int(bool(record.get("is_retracted"))),
        "is_oa": int(bool((record.get("open_access") or {}).get("is_oa"))),
        "source_dataset": "OpenAlex",
        "collected_at_utc": utc_now(),
    }


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def choose_oag_publications(author_to_papers, n=25, seed=42):
    rng = random.Random(seed)
    authors = [a for a, papers in author_to_papers.items() if isinstance(papers, list) and papers]
    authors.sort()
    rng.shuffle(authors)
    selected = []
    seen = set()
    for name in authors:
        choices = [p for p in author_to_papers[name] if isinstance(p, str) and len(p.strip()) >= 15]
        if not choices:
            continue
        paper = rng.choice(choices)
        key = norm(paper)
        if key in seen:
            continue
        seen.add(key)
        selected.append({"oag_author": name, "oag_title": paper})
        if len(selected) == n:
            break
    return selected


def select_match(oag_title, oag_author, candidates):
    """Return (decision, best work or None, title similarity, author similarity).

    Fail closed on ambiguity, retractions, or lack of author evidence.
    """
    scored = []
    for rec in candidates:
        ts = title_score(oag_title, rec.get("title") or rec.get("display_name"))
        aus = author_similarity(oag_author, rec.get("authorships"))
        scored.append((ts, aus, rec))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    if not scored:
        return "unmatched", None, 0.0, 0.0
    ts, aus, best = scored[0]
    if best.get("is_retracted"):
        return "review_retracted", best, ts, aus
    accepted = [(s, a, r) for s, a, r in scored if s >= 0.975 and a >= 0.90 and not r.get("is_retracted")]
    if len({r.get("id") for _, _, r in accepted}) > 1:
        return "review_ambiguous", best, ts, aus
    if ts >= 0.975 and aus >= 0.90:
        return "accepted", best, ts, aus
    if ts >= 0.83 and aus >= 0.60:
        return "review", best, ts, aus
    return "unmatched", best, ts, aus


class OpenAlexClient:
    def __init__(self, key=None, pause=1.1, offline=False):
        self.key = key
        self.pause = pause
        self.offline = offline
        self.calls = 0

    def search(self, cache_path, params):
        """Search OpenAlex, reusing successfully saved responses on reruns.

        Retry transient network failures. Fail clearly on exhausted API budget;
        never misclassify rate limiting as an unmatched publication.
        """
        if cache_path.exists():
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("results"), list):
                    return data["results"], "cached"
                raise ValueError(f"Unexpected cached OpenAlex response: {cache_path}")
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid cached JSON at {cache_path}: {exc}") from exc
        if self.offline:
            return [], "cache_missing"

        url = BASE_URL + "?" + urlencode(params)
        headers = {"User-Agent": "ResearchPath-Academic-Pilot/0.2 (metadata research)", "Accept": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        request = Request(url, headers=headers)

        max_attempts = 5
        for attempt in range(max_attempts):
            try:
                with urlopen(request, timeout=35) as response:
                    data = json.loads(response.read().decode("utf-8"))
                if not isinstance(data, dict) or not isinstance(data.get("results"), list):
                    raise ValueError("Unexpected OpenAlex API response format")
                # Save successful responses atomically so an interruption never
                # leaves a truncated cache file that would block resumption.
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = cache_path.with_suffix(".json.tmp")
                tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp_path.replace(cache_path)
                self.calls += 1
                time.sleep(self.pause)
                return data["results"], "downloaded"
            except HTTPError as err:
                code = err.code
                details = ""
                reason = ""
                if code in (403, 429):
                    try:
                        body = json.loads(err.read().decode("utf-8"))
                        reason = str(body.get("reason") or body.get("code") or "")
                        details = str(body.get("message") or "")[:180]
                    except (ValueError, UnicodeError, OSError):
                        pass
                if code == 429 and (reason == "daily_budget" or "daily budget" in details.lower()):
                    raise RuntimeError(
                        "OpenAlex daily API budget exhausted (HTTP 429). "
                        "Your existing downloaded JSON cache is safe. "
                        "Use a free API key or resume after the budget reset at midnight UTC."
                    ) from err
                if code == 403:
                    raise RuntimeError(
                        f"OpenAlex denied the request (HTTP 403; {reason or details or 'check API key'}). "
                        "Check your API key and its activation."
                    ) from err
                if code in (429, 500, 502, 503, 504):
                    if attempt == max_attempts - 1:
                        raise RuntimeError(
                            f"OpenAlex HTTP {code} persisted after {max_attempts} attempts "
                            f"({reason or details or 'transient or budget limit'}). "
                            "Cached successful results remain available; rerun with the same output path."
                        ) from err
                    try:
                        retry_after = float(err.headers.get("Retry-After", ""))
                        delay = max(1.0, min(60.0, retry_after))
                    except (ValueError, TypeError):
                        delay = min(60.0, 2 ** attempt)
                    print(f"  HTTP {code}: retrying after {delay:g}s (attempt {attempt + 1}/{max_attempts})")
                    time.sleep(delay)
                    continue
                return [], f"HTTP {code}: {reason or details}".rstrip(": ")
            except (URLError, RemoteDisconnected, IncompleteRead, ConnectionError, TimeoutError) as err:
                if attempt == max_attempts - 1:
                    raise RuntimeError(
                        f"OpenAlex connection failed after {max_attempts} attempts: {err}. "
                        "Successfully downloaded responses are cached; rerun the same command."
                    ) from err
                delay = min(60.0, 2 ** attempt)
                print(f"  Network interruption ({type(err).__name__}); retrying after {delay:g}s "
                      f"(attempt {attempt + 1}/{max_attempts})")
                time.sleep(delay)
        raise RuntimeError("OpenAlex search exhausted all retries")


def run_pilot(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "raw_openalex_responses"
    client = OpenAlexClient(key=os.environ.get("OPENALEX_API_KEY"), pause=args.pause, offline=args.offline)

    sample = []
    interests = {}
    if not args.skip_oag:
        oag_file = args.data_dir / "t_author_paper.json"
        if not oag_file.is_file():
            raise FileNotFoundError(f"Cannot find {oag_file} — specify --data-dir, or use --skip-oag")
        with oag_file.open(encoding="utf-8") as f:
            scholar_papers = json.load(f)
        label_file = args.data_dir / "t_author_interest.json"
        if label_file.exists():
            with label_file.open(encoding="utf-8") as f:
                interests = json.load(f)
        sample = choose_oag_publications(scholar_papers, n=args.oag_count)
        print(f"Selected {len(sample)} original OAG author-title pairs")
    else:
        print("Skipping OAG matching; only downloading and inspecting recent OpenAlex records")

    match_rows, joined_rows, matched_works, manifest = [], [], {}, []
    for i, original in enumerate(sample, 1):
        params = {"search.title": original["oag_title"], "per_page": 5}
        result, status = client.search(cache / f"oag_{i:04d}.json", params)
        decision, matched, ts, aus = select_match(original["oag_title"], original["oag_author"], result)
        if status not in ("downloaded", "cached"):
            decision = "unavailable"
        work_id = (matched or {}).get("id", "")
        match_rows.append({
            "sample_id": f"OAG_{i:04d}", "oag_author": original["oag_author"], "oag_paper_title": original["oag_title"],
            "openalex_work_id": work_id, "openalex_title": (matched or {}).get("title", ""),
            "title_similarity": round(ts, 4), "author_similarity": round(aus, 4),
            "decision": decision, "api_status": status,
            "provenance": "OAG-Bench title+author matched to OpenAlex metadata (automated screening)"})
        manifest.append({"request_id": f"oag_{i:04d}", "kind": "oag_title_search", "query": original["oag_title"], "result_count": len(result), "status": status})
        if decision == "accepted":
            works = slim_work(matched)
            matched_works[works["openalex_id"]] = works
            joined_rows.append({
                "oag_author": original["oag_author"], "oag_paper_title": original["oag_title"],
                "openalex_work_id": works["openalex_id"], "openalex_doi": works["doi"],
                "openalex_year": works["year"], "openalex_abstract": works["abstract"],
                "oag_existing_interest_labels_json": json.dumps(interests.get(original["oag_author"], []), ensure_ascii=False),
                "join_decision": decision,
                "labels_are_thesis_suitability_ground_truth": False,
            })
        print(f"OAG {i:>2}/{len(sample)}: {decision} (title={ts:.3f}, author={aus:.3f})"
              + (f" [API: {status}]" if status not in ("downloaded", "cached") else ""))

    direction_candidates = []
    for i, query in enumerate(TOPIC_QUERIES, 1):
        params = {"search.title_abstract_keywords": query,
                  "filter": f"from_publication_date:{args.from_date}", "per_page": args.per_topic}
        result, status = client.search(cache / f"topic_{i:02d}.json", params)
        manifest.append({"request_id": f"topic_{i:02d}", "kind": "topic_search", "query": query, "result_count": len(result), "status": status})
        for rec in result:
            if rec.get("is_retracted"):
                continue
            row = slim_work(rec)
            row.update({"discovery_query": query, "is_human_validated_for_direction": False,
                        "is_suitability_label": False})
            direction_candidates.append(row)
        print(f"Topic {i}/{len(TOPIC_QUERIES)}: {len(result)} results ({status})")

    matches_cols = ["sample_id", "oag_author", "oag_paper_title", "openalex_work_id", "openalex_title", "title_similarity", "author_similarity", "decision", "api_status", "provenance"]
    work_cols = ["openalex_id", "doi", "title", "year", "date", "abstract", "has_abstract", "authors_json", "topics_json", "primary_topic", "venue", "is_retracted", "is_oa", "source_dataset", "collected_at_utc"]
    joined_cols = ["oag_author", "oag_paper_title", "openalex_work_id", "openalex_doi", "openalex_year", "openalex_abstract", "oag_existing_interest_labels_json", "join_decision", "labels_are_thesis_suitability_ground_truth"]
    candidates_cols = work_cols + ["discovery_query", "is_human_validated_for_direction", "is_suitability_label"]
    write_csv(out / "oag_openalex_match_audit.csv", match_rows, matches_cols)
    write_csv(out / "oag_openalex_accepted_joins.csv", joined_rows, joined_cols)
    write_csv(out / "openalex_matched_works.csv", list(matched_works.values()), work_cols)
    write_csv(out / "openalex_recent_candidate_works.csv", direction_candidates, candidates_cols)
    write_csv(out / "request_manifest.csv", manifest, ["request_id", "kind", "query", "result_count", "status"])

    summarize(out, client.calls, args)


def summarize(out, calls, args=None):
    matches = read_csv(out / "oag_openalex_match_audit.csv")
    joined = read_csv(out / "oag_openalex_accepted_joins.csv")
    matched_works = read_csv(out / "openalex_matched_works.csv")
    recent = read_csv(out / "openalex_recent_candidate_works.csv")
    manifest = read_csv(out / "request_manifest.csv")
    unique_recent = {x["openalex_id"]: x for x in recent if x.get("openalex_id")}
    report = {
        "generated_utc": utc_now(), "source_datasets": ["OAG-Bench", "OpenAlex"],
        "oag_papers_searched": len(matches),
        "matching_decisions": dict(Counter(x["decision"] for x in matches)),
        "accepted_publication_joins": len(joined),
        "matched_works_with_abstract": sum(x.get("has_abstract") == "1" for x in matched_works),
        "recent_topic_results": len(recent), "unique_recent_works": len(unique_recent),
        "unique_recent_works_with_abstract": sum(x.get("has_abstract") == "1" for x in unique_recent.values()),
        "unique_recent_with_doi": sum(bool(x.get("doi")) for x in unique_recent.values()),
        "unique_recent_with_topic": sum(bool(x.get("primary_topic")) for x in unique_recent.values()),
        "api_requests_made_in_this_run": calls,
        "request_errors": [x for x in manifest if x.get("status") not in ("downloaded", "cached")],
        "limitations": [
            "OAG authors and papers are sampled, not fully integrated.",
            "OAG source names are not verified person identities in OpenAlex.",
            "Only accepted title-plus-author matches are joined automatically; review and unmatched are excluded.",
            "OpenAlex topic-search hits are not confirmed direction assignments or thesis-suitability labels.",
            "OAG researcher-interest labels are not future thesis suitability ground truth.",
        ],
    }
    (out / "inspection_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PILOT SUMMARY ===")
    print(json.dumps({k: v for k, v in report.items() if k != "limitations"}, ensure_ascii=False, indent=2))
    print(f"\nInspect: {out / 'inspection_report.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/collected/raw_data"))
    parser.add_argument("--output", type=Path, default=Path("data/collected/openalex_pilot"))
    parser.add_argument("--oag-count", type=int, default=25)
    parser.add_argument("--per-topic", type=int, default=10)
    parser.add_argument("--from-date", type=str, default="2020-01-01")
    parser.add_argument("--pause", type=float, default=1.1, help="seconds between successful requests")
    parser.add_argument("--skip-oag", action="store_true", help="inspect OpenAlex alone, no OAG raw files required")
    parser.add_argument("--offline", action="store_true", help="only use already-downloaded raw JSON response cache")
    parser.add_argument("--inspect-only", action="store_true", help="summarize output files without API requests")
    args = parser.parse_args()
    if not (0 <= args.oag_count <= 1000 and 1 <= args.per_topic <= 100 and 0 <= args.pause <= 20):
        parser.error("Use 0<=oag-count<=1000; 1<=per-topic<=100; 0<=pause<=20")
    if args.inspect_only:
        summarize(args.output, calls=0, args=args)
    else:
        try:
            run_pilot(args)
        except (FileNotFoundError, json.JSONDecodeError, RuntimeError, ValueError) as exc:
            sys.exit(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
