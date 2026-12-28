"""SentenceTransformer semantic ranking."""
import numpy as np
import pandas as pd
from ...data import profile_text, direction_text
from .base import Ranked, _sorted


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
