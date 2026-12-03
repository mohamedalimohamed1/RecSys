"""Smoke-test metric pipeline using deliberately synthetic relevance judgments."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from researchpath.data import load_directions, load_profiles, load_qrels
from researchpath.models import TFIDFRanker, SemanticRanker, HybridRanker
from researchpath.evaluation import evaluate_ranker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-semantic", action="store_true")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    directions = load_directions(ROOT / "data/sample/directions.csv")
    profiles = load_profiles(ROOT / "data/sample/profiles.csv")
    qrels = load_qrels(ROOT / "data/sample/qrels.csv")
    rankers = [TFIDFRanker(directions)]
    if args.include_semantic:
        rankers.extend([SemanticRanker(directions), HybridRanker(directions)])
    frames = [evaluate_ranker(r, profiles, directions, qrels, k=args.top_k) for r in rankers]
    import pandas as pd
    result = pd.concat(frames)
    print("SYNTHETIC TEST LABELS — METRICS ARE NOT SCIENTIFIC RESULTS")
    print(result.groupby("model").mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
