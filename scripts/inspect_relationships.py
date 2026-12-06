
from pathlib import Path
from collections import Counter
import json

DATA_DIR = Path("data/collected/raw_data")


def load_json(filename):
    with (DATA_DIR / filename).open(
        "r", encoding="utf-8"
    ) as f:
        return json.load(f)


def load_lines(filename):
    return [
        line.strip()
        for line in (DATA_DIR / filename).read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
        if line.strip()
    ]


interests = load_json("t_author_interest.json")
train_papers = load_json("t_author_paper.json")
other_papers = load_json("p_author_paper_final.json")

labels = load_lines("labels.txt")
test_authors = load_lines("task2_test_final.txt")

print("=== DATASET COUNTS ===")
print("Interest labels:", len(labels))
print("Authors with interest labels:", len(interests))
print("Authors in t_author_paper:", len(train_papers))
print("Authors in p_author_paper_final:", len(other_papers))
print("Authors in test list:", len(test_authors))

print("\n=== AUTHOR RELATIONSHIPS ===")
interest_authors = set(interests)
train_authors = set(train_papers)
other_authors = set(other_papers)
test_set = set(test_authors)

print("Interest + training-paper overlap:",
      len(interest_authors & train_authors))

print("Test authors + other-paper overlap:",
      len(test_set & other_authors))

print("Test authors with interest labels:",
      len(test_set & interest_authors))

print("\n=== RESEARCH INTERESTS ===")
interest_counts = Counter(
    interest.strip().casefold()
    for author_interests in interests.values()
    for interest in author_interests
)

print("Unique interests:", len(interest_counts))
print("Top 15 interests:")

for interest, count in interest_counts.most_common(15):
    print(f"  {interest}: {count}")

vocabulary = {x.casefold() for x in labels}

missing_labels = set(interest_counts) - vocabulary

print("Interests not found in labels.txt:",
      len(missing_labels))
print("Examples:", sorted(missing_labels)[:10])

print("\n=== PUBLICATION COUNTS ===")

for name, data in [
    ("Training authors", train_papers),
    ("Other authors", other_papers)
]:
    counts = [
        len(papers)
        for papers in data.values()
        if isinstance(papers, list)
    ]

    print(name)
    print("  Total author-publication links:", sum(counts))
    print("  Average papers per author:",
          round(sum(counts) / len(counts), 2)
          if counts else 0)
    print("  Maximum papers:", max(counts, default=0))

print("\n=== TRAINING FILE STRUCTURE ===")
raw_training = (DATA_DIR / "training.txt").read_text(
    encoding="utf-8", errors="replace"
)

blocks = [
    b.strip()
    for b in raw_training.split("\n\n")
    if b.strip()
]

print("Blank-line-separated blocks:", len(blocks))

for i, block in enumerate(blocks[:3], 1):
    print(f"\nBlock {i}:")
    print(repr(block[:500]))

print("\n=== PAPERS FILE STRUCTURE ===")

with (DATA_DIR / "papers.txt").open(
    "r", encoding="utf-8", errors="replace"
) as f:

    count = 0

    for line in f:
        line = line.strip()

        if line:
            print(repr(line[:180]))
            count += 1

        if count >= 25:
            break
