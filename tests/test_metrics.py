import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from researchpath.evaluation import evaluate_topk
from researchpath.data import load_directions, load_profiles
from researchpath.models import TFIDFRanker


class RankingTests(unittest.TestCase):
    def test_perfect_ranking(self):
        result = evaluate_topk(["a", "b", "c"], {"a": 3, "b": 2, "c": 0}, k=2)
        self.assertAlmostEqual(result["ndcg@2"], 1.0)
        self.assertAlmostEqual(result["precision@2"], 1.0)

    def test_missing_labels_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_topk(["a", "b"], {"a": 3, "b": 2, "c": 0}, k=2)

    def test_tfidf_ranker_returns_valid_candidates(self):
        directions = load_directions(ROOT / "data/sample/directions.csv")
        profiles = load_profiles(ROOT / "data/sample/profiles.csv")
        result = TFIDFRanker(directions).rank(profiles.iloc[0], k=3)
        self.assertEqual(len(result), 3)
        self.assertEqual(len(set(x.direction_id for x in result)), 3)


if __name__ == "__main__":
    unittest.main()
