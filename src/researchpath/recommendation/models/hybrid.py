"""Illustrative weighted hybrid ranking."""
import numpy as np
import pandas as pd
from numbers import Real
from ...data import split_tags
from .base import Ranked
from .semantic import SemanticRanker


class HybridRanker(SemanticRanker):
    name = "hybrid"

    def __init__(self, directions: pd.DataFrame, semantic_weight: float = 0.65,
                 skills_weight: float = 0.25, interests_weight: float = 0.10,
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        weights = [semantic_weight, skills_weight, interests_weight]
        if any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x < 0 for x in weights) or not np.isclose(sum(weights), 1):
            raise ValueError("Hybrid weights must be finite nonnegative numbers summing to 1")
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
