"""Load interest benchmark tables into existing text-model input schemas.

No annotations are read by this adapter. `background` is a technical carrier
for source publication titles; it does not assert academic qualifications.
"""
from pathlib import Path
import pandas as pd
from researchpath.data import load_profiles


def load_interest_model_views(benchmark_dir, representation='masked', split=None):
    root=Path(benchmark_dir)
    if representation not in ('masked','original_titles'): raise ValueError('Unknown representation')
    if split is not None and split not in ('train','validation','heldout'): raise ValueError('Unknown split')
    profiles=load_profiles(root/('profiles_'+representation+'.csv'))
    if split is not None:
        assignments=pd.read_csv(root/'split_assignments.csv',dtype=str).fillna('')
        allowed=set(assignments.loc[assignments['split']==split,'profile_id'])
        profiles=profiles[profiles['profile_id'].isin(allowed)].copy()
    candidates=pd.read_csv(root/'candidate_interests.csv',dtype=str).fillna('')
    directions=pd.DataFrame({'direction_id':candidates['interest_id'],'title':candidates['source_label']})
    for col in ('description','methods','skills','topics','supporting_works'): directions[col]=''
    return profiles.reset_index(drop=True), directions
