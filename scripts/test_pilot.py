"""Deterministic local tests; no real datasets and no network needed."""
import tempfile
import unittest
from pathlib import Path
from openalex_integration_pilot import (
    unroll_abstract, select_match, choose_oag_publications,
    slim_work, write_csv, read_csv
)


class TestPilot(unittest.TestCase):
    def setUp(self):
        self.paper = {
            "id": "https://openalex.org/WTEST", "title": "Explainable Networks for Cybersecurity",
            "authorships": [{"author": {"display_name": "Ada Example"}, "raw_author_name": "Ada Example"}],
            "abstract_inverted_index": {"Hello": [0], "research": [1]},
            "publication_year": 2023, "doi": "https://doi.org/10.0000/example",
            "topics": [{"display_name": "Cybersecurity"}],
            "primary_topic": {"display_name": "Cybersecurity"},
        }

    def test_confident_title_and_author_match(self):
        label, result, ts, author = select_match("Explainable Networks for Cybersecurity", "Ada Example", [self.paper])
        self.assertEqual(label, "accepted")
        self.assertEqual(result["id"], self.paper["id"])
        self.assertEqual(ts, 1.0)
        self.assertEqual(author, 1.0)

    def test_identical_title_wrong_author_not_joined(self):
        label, _, _, author = select_match("Explainable Networks for Cybersecurity", "John Smith", [self.paper])
        self.assertNotEqual(label, "accepted")
        self.assertLess(author, 0.9)

    def test_ambiguity_not_automatically_joined(self):
        copy = dict(self.paper, id="https://openalex.org/WTEST2")
        label, *_ = select_match("Explainable Networks for Cybersecurity", "Ada Example", [self.paper, copy])
        self.assertEqual(label, "review_ambiguous")

    def test_retracted_not_automatically_joined(self):
        copy = dict(self.paper, is_retracted=True)
        label, *_ = select_match("Explainable Networks for Cybersecurity", "Ada Example", [copy])
        self.assertEqual(label, "review_retracted")

    def test_abstract_reconstruction(self):
        self.assertEqual(unroll_abstract({"Learning": [0], "systems": [2], "recommendation": [1]}),
                         "Learning recommendation systems")
        self.assertEqual(unroll_abstract(None), "")

    def test_work_projection(self):
        result = slim_work(self.paper)
        self.assertEqual(result["has_abstract"], 1)
        self.assertEqual(result["abstract"], "Hello research")
        self.assertEqual(result["primary_topic"], "Cybersecurity")

    def test_sample_and_csv_roundtrip(self):
        records = {"Ada Example": ["Deep neural networks for cybersecurity"],
                   "Bob Example": ["Research direction recommendation using graph embeddings"]}
        self.assertEqual(choose_oag_publications(records, n=2), choose_oag_publications(records, n=2))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "table.csv"
            write_csv(path, [{"name": "Zoë", "n": 1}], ["name", "n"])
            self.assertEqual(read_csv(path)[0]["name"], "Zoë")


if __name__ == "__main__":
    unittest.main()
