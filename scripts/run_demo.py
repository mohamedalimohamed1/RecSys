"""Run a recommendation for one synthetic demo profile."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from researchpath.data import load_directions, load_profiles
from researchpath.models import TFIDFRanker, SemanticRanker, HybridRanker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["tfidf", "semantic", "hybrid"], default="tfidf")
    parser.add_argument("--profile", default="P01")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    profiles = load_profiles(ROOT / "data/sample/profiles.csv")
    directions = load_directions(ROOT / "data/sample/directions.csv")
    selected = profiles.loc[profiles.profile_id.eq(args.profile)]
    if selected.empty:
        raise SystemExit(f"Unknown profile {args.profile}; choose from {list(profiles.profile_id)}")
    rankers = {"tfidf": TFIDFRanker, "semantic": SemanticRanker, "hybrid": HybridRanker}
    ranker = rankers[args.model](directions)
    results = ranker.rank(selected.iloc[0], k=args.top_k)
    print("SYNTHETIC DATA ONLY — rankings are for workflow testing, not research findings")
    for position, result in enumerate(results, 1):
        row = directions.loc[directions.direction_id.eq(result.direction_id)].iloc[0]
        print(f"{position:>2}. {row.title}  [score={result.score:.3f}]")
        print(f"    {row.description}")
        print(f"    Supporting reference: {row.supporting_works}")
        if result.semantic_score is not None:
            print(f"    Components: semantic={result.semantic_score:.3f}, "
                  f"skills={result.skill_overlap:.3f}, interests={result.interest_overlap:.3f}")


if __name__ == "__main__":
    main()
