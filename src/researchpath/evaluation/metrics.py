"""Top-K ranking metrics; requires completely judged candidate pools."""
import math
from collections.abc import Sequence
import pandas as pd


def evaluate_topk(ranked_ids: Sequence[str], relevance: dict[str, int], k: int,
                  threshold: int = 2) -> dict[str, float]:
    if k <= 0 or k > len(relevance):
        raise ValueError("k must be positive and <= the size of the fully judged pool")
    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("Ranked direction IDs must be unique")
    if set(ranked_ids) != set(relevance):
        raise ValueError("Evaluation requires a full ranking of the judged candidate pool")
    top = list(ranked_ids)[:k]
    dcg = sum((2 ** relevance[did] - 1) / math.log2(i + 2)
              for i, did in enumerate(top))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2 ** grade - 1) / math.log2(i + 2)
               for i, grade in enumerate(ideal))
    relevant_at_k = sum(relevance[did] >= threshold for did in top)
    total_relevant = sum(grade >= threshold for grade in relevance.values())
    return {
        f"ndcg@{k}": float(dcg / idcg if idcg else 0.0),
        f"precision@{k}": float(relevant_at_k / k),
        f"recall@{k}": float(relevant_at_k / total_relevant if total_relevant else 0.0),
    }


def evaluate_ranker(ranker, profiles: pd.DataFrame, directions: pd.DataFrame,
                    qrels: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    direction_ids = set(directions["direction_id"])
    rows = []
    for _, profile in profiles.iterrows():
        pid = profile["profile_id"]
        judgments = qrels[qrels["profile_id"] == pid]
        if judgments.empty:
            continue
        if set(judgments["direction_id"]) != direction_ids:
            raise ValueError(
                f"Profile {pid} is not fully judged. Do not treat unknown labels as 0. "
                "Obtain complete judgments for a fixed candidate pool first."
            )
        ranking = ranker.rank(profile, k=len(directions))
        grades = dict(zip(judgments["direction_id"], judgments["relevance"]))
        metrics = evaluate_topk([x.direction_id for x in ranking], grades, k)
        rows.append({"profile_id": pid, "model": ranker.name, **metrics})
    if not rows:
        raise ValueError("No profiles with evaluation judgments")
    return pd.DataFrame(rows)
