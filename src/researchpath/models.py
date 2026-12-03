"""Transparent retrieval baselines and a simple profile-aware hybrid ranking model."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .data import profile_text, direction_text, split_tags


@dataclass
class Ranked:
    direction_id: str
    score: float
    semantic_score: float | None = None
    skill_overlap: float | None = None
    interest_overlap: float | None = None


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


class SemanticRanker:
    name = "semantic"

    def __init__(self, directions: pd.DataFrame,
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Semantic models need: pip install -r requirements-semantic.txt"
            ) from exc
        self.directions = directions.reset_index(drop=True)
        self.model = SentenceTransformer(model_name)
        docs = [direction_text(row) for _, row in self.directions.iterrows()]
        self.embeddings = self.model.encode(docs, normalize_embeddings=True, show_progress_bar=False)

    def score_all(self, profile: pd.Series) -> np.ndarray:
        query = self.model.encode([profile_text(profile)], normalize_embeddings=True,
                                  show_progress_bar=False)[0]
        return np.asarray(self.embeddings @ query, dtype=float)

    def rank(self, profile: pd.Series, k: int = 5) -> list[Ranked]:
        return _sorted(self.directions, self.score_all(profile), k)


class HybridRanker(SemanticRanker):
    name = "hybrid"

    def __init__(self, directions: pd.DataFrame, semantic_weight: float = 0.65,
                 skills_weight: float = 0.25, interests_weight: float = 0.10,
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        weights = [semantic_weight, skills_weight, interests_weight]
        if any(x < 0 for x in weights) or not np.isclose(sum(weights), 1):
            raise ValueError("Nonnegative hybrid weights must sum to 1")
        super().__init__(directions, model_name)
        self.weights = weights  # Illustrative defaults; tune on validation labels.

    def rank(self, profile: pd.Series, k: int = 5) -> list[Ranked]:
        semantic = np.maximum(self.score_all(profile), 0.0)
        user_skills = split_tags(profile["skills"])
        user_interests = split_tags(profile["interests"])
        skill_scores = []
        interest_scores = []
        for _, item in self.directions.iterrows():
            required = split_tags(item["skills"])
            topic_tags = split_tags(item["topics"])
            skill_scores.append(len(user_skills & required) / len(required) if required else 0.0)
            interest_scores.append(len(user_interests & topic_tags) / len(topic_tags) if topic_tags else 0.0)
        skills = np.asarray(skill_scores)
        interests = np.asarray(interest_scores)
        final = (self.weights[0] * semantic + self.weights[1] * skills
                 + self.weights[2] * interests)
        order = sorted(range(len(final)), key=lambda i: (-float(final[i]), self.directions.iloc[i]["direction_id"]))
        return [Ranked(direction_id=str(self.directions.iloc[i]["direction_id"]),
                       score=float(final[i]), semantic_score=float(semantic[i]),
                       skill_overlap=float(skills[i]), interest_overlap=float(interests[i]))
                for i in order[:min(k, len(order))]]


def _sorted(directions: pd.DataFrame, scores: np.ndarray, k: int) -> list[Ranked]:
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), directions.iloc[i]["direction_id"]))
    return [Ranked(direction_id=str(directions.iloc[i]["direction_id"]), score=float(scores[i]))
            for i in order[:min(k, len(order))]]
