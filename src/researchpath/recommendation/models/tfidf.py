"""TF-IDF content-based ranking."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ...data import profile_text, direction_text
from .base import Ranked, _sorted


class TFIDFRanker:
    name = "tfidf"

    def __init__(self, directions: pd.DataFrame):
        self.directions = directions.reset_index(drop=True)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(
            [direction_text(row) for _, row in self.directions.iterrows()]
        )

    def rank(self, profile: pd.Series, k: int = 5) -> list[Ranked]:
        query = self.vectorizer.transform([profile_text(profile)])
        scores = cosine_similarity(query, self.matrix).ravel()
        return _sorted(self.directions, scores, k)
