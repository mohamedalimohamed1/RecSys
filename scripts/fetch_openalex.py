"""Optional metadata retrieval, not a final dataset selector. No requests happen on import."""
import argparse
import csv
import os
from pathlib import Path
import sys
import time
import requests

ROOT = Path(__file__).resolve().parents[1]


def reconstruct_abstract(inverted: dict | None) -> str:
    if not inverted:
        return ""
    positions = [(int(pos), word) for word, locations in inverted.items() for pos in locations]
    return " ".join(word for _, word in sorted(positions))


def main():
    parser = argparse.ArgumentParser(description="Fetch OpenAlex works for a pilot query")
    parser.add_argument("--query", required=True, help="Search query, e.g. 'explainable network security'")
    parser.add_argument("--max-records", type=int, default=20)
    parser.add_argument("--out", default=str(ROOT / "data/collected/openalex_pilot.csv"))
    args = parser.parse_args()
    if not 1 <= args.max_records <= 1000:
        parser.error("--max-records must be between 1 and 1000")
    key = os.getenv("OPENALEX_API_KEY", "")
    if not key:
        print("Notice: no OPENALEX_API_KEY set; OpenAlex may apply tighter access limits.", file=sys.stderr)
    all_records = []
    session = requests.Session()
    page = 1
    while len(all_records) < args.max_records:
        params = {
            "search": args.query,
            "per_page": min(100, args.max_records - len(all_records)),
            "page": page,
            "select": "id,title,publication_year,doi,abstract_inverted_index,primary_topic,is_retracted",
        }
        if key:
            params["api_key"] = key
        response = session.get("https://api.openalex.org/works", params=params, timeout=30)
        response.raise_for_status()
        works = response.json().get("results", [])
        if not works:
            break
        for work in works:
            if work.get("is_retracted"):
                continue
            topic = work.get("primary_topic") or {}
            all_records.append({
                "openalex_id": work.get("id", ""),
                "title": work.get("title", ""),
                "year": work.get("publication_year", ""),
                "abstract": reconstruct_abstract(work.get("abstract_inverted_index")),
                "primary_topic": topic.get("display_name", ""),
                "doi": work.get("doi", ""),
            })
            if len(all_records) >= args.max_records:
                break
        page += 1
        time.sleep(0.3)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["openalex_id", "title", "year", "abstract", "primary_topic", "doi"]
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_records)
    missing = sum(not row["abstract"] for row in all_records)
    print(f"Saved {len(all_records)} works to {output}; {missing} have no abstract.")
    print("This is a pilot metadata extract, NOT a labelled relevance dataset.")


if __name__ == "__main__":
    main()
