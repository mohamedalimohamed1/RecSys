"""OAG-Bench (author-interest prediction) quality and metadata audit.

Usage (from the RecSys project root):
    python audit_oag_quality.py --data-dir data/collected/raw_data

Reads the dataset without changing any source files. The large papers.txt file
is streamed line by line. Summary files are written under reports/oag_quality/.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path


def normal(text: str) -> str:
    """Normalise text for exploratory matching (not a definitive paper ID)."""
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text.rstrip(" .")


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as handle:
        result = json.load(handle)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return result


def load_labels(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        return [normal(line) for line in handle if line.strip()]


def paper_audit(path: Path, titles_of_interest: set[str]):
    """Stream papers.txt, treating #index lines as record boundaries.

    Common AMiner-style fields:
      #index = identifier, #* = title, #@ = authors,
      #t = year, #c = venue, #! = abstract, #% = cited paper.
    """
    counts = Counter()
    matched_titles: set[str] = set()
    years = Counter()
    samples = []
    record = {}

    def flush():
        if not record:
            return
        counts["records"] += 1
        for field in ("title", "authors", "year", "venue", "abstract"):
            if record.get(field):
                counts[f"with_{field}"] += 1
        if record.get("references"):
            counts["with_references"] += 1
        if record.get("year"):
            years[record["year"]] += 1
        title = normal(record.get("title", ""))
        if title and title in titles_of_interest:
            matched_titles.add(title)
        if len(samples) < 4 and record.get("title"):
            samples.append({
                "title": record.get("title", "")[:180],
                "year": record.get("year"),
                "has_abstract": bool(record.get("abstract")),
                "abstract_preview": record.get("abstract", "")[:180],
            })

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            if line.startswith("#index"):
                flush()
                record = {"id": line[6:], "references": 0}
            elif not record:
                continue
            elif line.startswith("#*"):
                record["title"] = line[2:].strip()
            elif line.startswith("#@"):
                record["authors"] = line[2:].strip()
            elif line.startswith("#t"):
                record["year"] = line[2:].strip()
            elif line.startswith("#c"):
                record["venue"] = line[2:].strip()
            elif line.startswith("#!"):
                record["abstract"] = line[2:].strip()
            elif line.startswith("#%"):
                record["references"] += 1
    flush()

    total = counts["records"]
    return {
        "file": str(path),
        "records": total,
        "metadata_presence": {
            field: {
                "count": counts[f"with_{field}"],
                "percentage": round(100 * counts[f"with_{field}"] / total, 2)
                if total else 0,
            }
            for field in ("title", "authors", "year", "venue", "abstract")
        },
        "with_references": counts["with_references"],
        "unique_author_mapped_titles": len(titles_of_interest),
        "matched_author_mapped_titles": len(matched_titles),
        "author_mapped_title_match_pct": round(
            100 * len(matched_titles) / len(titles_of_interest), 2
        ) if titles_of_interest else 0,
        "note": "Title matching is approximate; missing matches may reflect naming, encoding, or source-version differences.",
        "year_counts_sample": dict(years.most_common(10)),
        "sample_records": samples,
    }


def write_csv(path: Path, header: list[str], rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/collected/raw_data"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/oag_quality"))
    args = parser.parse_args()
    data = args.data_dir
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    required = ["labels.txt", "t_author_interest.json", "t_author_paper.json",
                "p_author_paper_final.json", "task2_test_final.txt", "papers.txt"]
    missing = [name for name in required if not (data / name).is_file()]
    if missing:
        raise SystemExit("Missing dataset files: " + ", ".join(missing))

    print("Loading author-interest and author-publication mappings...")
    interest = load_json(data / "t_author_interest.json")
    train_papers = load_json(data / "t_author_paper.json")
    heldout_papers = load_json(data / "p_author_paper_final.json")
    vocabulary = set(load_labels(data / "labels.txt"))
    with (data / "task2_test_final.txt").open(
        "r", encoding="utf-8", errors="replace"
    ) as handle:
        test_names = {line.strip() for line in handle if line.strip()}

    labels_per_researcher = []
    frequency = Counter()
    for research_interests in interest.values():
        unique = {normal(x) for x in research_interests if str(x).strip()}
        labels_per_researcher.append(len(unique))
        frequency.update(unique)

    label_counts = sorted(labels_per_researcher)
    label_coverage = Counter({label: frequency.get(label, 0) for label in vocabulary})
    write_csv(
        out / "label_frequencies.csv",
        ["interest", "researcher_count", "in_vocabulary"],
        [(label, count, label in vocabulary)
         for label, count in sorted(label_coverage.items(), key=lambda x: (-x[1], x[0]))],
    )
    # Inspect a sample from both frequent and rare labels; do not presume labels are thesis topics.
    common = [x[0] for x in frequency.most_common(25)]
    rare = [k for k, v in sorted(frequency.items()) if v <= 2][:25]
    write_csv(out / "review_interest_categories.csv", ["type", "interest"],
              [("common", x) for x in common] + [("rare", x) for x in rare])

    known_titles = {
        normal(title)
        for mapping in (train_papers, heldout_papers)
        for papers in mapping.values()
        if isinstance(papers, list)
        for title in papers if str(title).strip()
    }

    print("Streaming papers.txt (large file; no full-file load)...")
    paper_stats = paper_audit(data / "papers.txt", known_titles)

    summary = {
        "counts": {
            "training_researchers_with_labels": len(interest),
            "training_researchers_with_papers": len(train_papers),
            "heldout_researchers_with_papers": len(heldout_papers),
            "test_researcher_names": len(test_names),
            "research_interest_vocabulary": len(vocabulary),
            "observed_unique_interest_labels": len(frequency),
        },
        "relationships": {
            "labelled_researchers_with_papers": len(set(interest) & set(train_papers)),
            "test_names_with_papers": len(test_names & set(heldout_papers)),
            "training_test_author_name_overlap": len(set(train_papers) & set(heldout_papers)),
            "test_names_with_interest_labels": len(test_names & set(interest)),
        },
        "label_quality": {
            "min_labels_per_researcher": min(label_counts, default=0),
            "median_labels_per_researcher": statistics.median(label_counts) if label_counts else 0,
            "mean_labels_per_researcher": round(statistics.mean(label_counts), 2) if label_counts else 0,
            "max_labels_per_researcher": max(label_counts, default=0),
            "labels_occurring_once": sum(v == 1 for v in frequency.values()),
            "labels_with_2_or_fewer_researchers": sum(v <= 2 for v in frequency.values()),
            "labels_with_5_or_fewer_researchers": sum(v <= 5 for v in frequency.values()),
            "labels_with_10_or_fewer_researchers": sum(v <= 10 for v in frequency.values()),
            "unused_vocabulary_labels": sorted(vocabulary - set(frequency)),
            "out_of_vocabulary_interest_labels": sorted(set(frequency) - vocabulary),
            "top_20_labels": frequency.most_common(20),
        },
        "papers": paper_stats,
        "interpretation": "Research-interest labels are NOT human suitability judgments for future thesis topics.",
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== AUDIT SUMMARY ===")
    print("Researchers with labelled interests:", len(interest))
    print("Observed interest categories:", len(frequency))
    print("Median labels per researcher:", summary["label_quality"]["median_labels_per_researcher"])
    print("Categories with <= 5 researchers:", summary["label_quality"]["labels_with_5_or_fewer_researchers"])
    print("Publication records:", paper_stats["records"])
    print("Abstract coverage:", paper_stats["metadata_presence"]["abstract"])
    print("Mapped paper-title match rate (%):", paper_stats["author_mapped_title_match_pct"])
    print("\nReports written to:", out.resolve())
    print("  summary.json")
    print("  label_frequencies.csv")
    print("  review_interest_categories.csv")


if __name__ == "__main__":
    main()
