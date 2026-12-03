"""Loading and validating profile, direction, and judgment records."""
from pathlib import Path
import pandas as pd

PROFILE_COLS = {"profile_id", "background", "interests", "skills", "previous_projects", "preferences"}
DIRECTION_COLS = {"direction_id", "title", "description", "methods", "skills", "topics", "supporting_works"}
QRELS_COLS = {"profile_id", "direction_id", "relevance"}


def load_table(path: str | Path, columns: set[str], key: str | None = None) -> pd.DataFrame:
    table = pd.read_csv(path, dtype=str).fillna("")
    missing = columns - set(table.columns)
    if missing:
        raise ValueError(f"{path}: missing columns: {sorted(missing)}")
    if key and (table[key].eq("").any() or table[key].duplicated().any()):
        raise ValueError(f"{path}: {key} must be nonempty and unique")
    return table


def load_profiles(path: str | Path) -> pd.DataFrame:
    return load_table(path, PROFILE_COLS, "profile_id")


def load_directions(path: str | Path) -> pd.DataFrame:
    return load_table(path, DIRECTION_COLS, "direction_id")


def load_qrels(path: str | Path) -> pd.DataFrame:
    table = load_table(path, QRELS_COLS)
    if table.duplicated(["profile_id", "direction_id"]).any():
        raise ValueError("Duplicate (profile_id, direction_id) judgments")
    table["relevance"] = pd.to_numeric(table["relevance"], errors="raise").astype(int)
    if not table["relevance"].between(0, 3).all():
        raise ValueError("Relevance must be an integer from 0 to 3")
    return table


def split_tags(value: object) -> set[str]:
    return {s.strip().lower() for s in str(value).split(";") if s.strip()}


def profile_text(profile: pd.Series) -> str:
    return " ".join(str(profile[k]) for k in
                    ["background", "interests", "skills", "previous_projects", "preferences"])


def direction_text(direction: pd.Series) -> str:
    return " ".join(str(direction[k]) for k in
                    ["title", "description", "methods", "skills", "topics"])
