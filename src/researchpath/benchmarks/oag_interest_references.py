"""Explicit opt-in partial-label reference interface; not used by inference."""
from pathlib import Path
import pandas as pd


def load_observed_interest_references(benchmark_dir):
    """Return source-observed positive edges; omitted candidates remain unjudged."""
    path=Path(benchmark_dir)/'source_label_positives.csv'
    rows=pd.read_csv(path,dtype=str,keep_default_na=False)
    required={'profile_id','interest_id','source_label','annotation_status','other_labels_status'}
    if not required <= set(rows): raise ValueError('Invalid reference schema')
    if rows.duplicated(['profile_id','interest_id']).any() or rows.profile_id.eq('').any() or rows.interest_id.eq('').any(): raise ValueError('Duplicate or empty reference key')
    if not rows.annotation_status.eq('source_observed').all() or not rows.other_labels_status.eq('unjudged').all(): raise ValueError('Invalid partial-label semantics')
    return rows
