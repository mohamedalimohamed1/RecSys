"""Shared ranking result and deterministic ordering."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Ranked:
    direction_id: str
    score: float
    semantic_score: float | None = None
    skill_overlap: float | None = None
    interest_overlap: float | None = None


def _sorted(directions: pd.DataFrame, scores: np.ndarray, k: int) -> list[Ranked]:
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), directions.iloc[i]["direction_id"]))
    return [Ranked(direction_id=str(directions.iloc[i]["direction_id"]), score=float(scores[i]))
            for i in order[:min(k, len(order))]]
