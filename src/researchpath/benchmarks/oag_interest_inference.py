"""Task 015: label-isolated, batched adapter to the existing recommendation models."""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from researchpath.data import profile_text
from researchpath.benchmarks.oag_interest_loader import load_interest_model_views
from researchpath.recommendation.models.semantic import SemanticRanker
from researchpath.recommendation.models.tfidf import TFIDFRanker
from researchpath.recommendation.models.hybrid import HybridRanker

EXPECTED_VOCAB='f87ca261675904ddf7855c1c7e00ad3caac98bf82f2f16875e2846644d2d9023'
INPUTS=('candidate_interests.csv','split_assignments.csv','profiles_masked.csv','profiles_original_titles.csv')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()


def load_inference_inputs(directory,split,representation,expected_count=789):
    root=Path(directory)
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if split not in ('validation','heldout','train') or representation not in ('masked','original_titles'): raise ValueError('Unknown split or representation')
    for name in INPUTS:
        if sha(root/name)!=manifest['output_sha256'].get(name): raise ValueError('Benchmark hash mismatch: '+name)
    if expected_count==789 and manifest['output_sha256']['candidate_interests.csv']!=EXPECTED_VOCAB: raise ValueError('Unexpected vocabulary hash')
    profiles,candidates=load_interest_model_views(root,representation,split)
    assignments=pd.read_csv(root/'split_assignments.csv',dtype=str,keep_default_na=False)
    if assignments.profile_id.eq('').any() or assignments.profile_id.duplicated().any() or assignments.source_key.duplicated().any(): raise ValueError('Duplicate or empty split ID')
    if not set(assignments.split)<= {'train','validation','heldout'}: raise ValueError('Invalid assignment')
    selected=assignments[assignments.split==split]
    if len(profiles)!=len(selected) or set(profiles.profile_id)!=set(selected.profile_id) or profiles.profile_id.duplicated().any(): raise ValueError('Profile/split mismatch')
    if len(candidates)!=expected_count or candidates.direction_id.duplicated().any() or candidates.direction_id.eq('').any(): raise ValueError('Invalid candidate universe')
    if any(not re.fullmatch(r'interest:[0-9a-f]{64}',x) for x in candidates.direction_id): raise ValueError('Invalid candidate ID')
    if any(candidates[c].str.strip().ne('').any() for c in ('description','methods','skills','topics','supporting_works')): raise ValueError('Unexpected candidate features')
    if any(profiles[c].str.strip().ne('').any() for c in ('interests','skills','previous_projects','preferences')): raise ValueError('Unexpected profile features')
    if profiles.background.str.strip().eq('').any(): raise ValueError('Empty profile')
    return profiles.sort_values('profile_id',kind='stable').reset_index(drop=True),candidates.sort_values('direction_id',kind='stable').reset_index(drop=True),manifest


def budget_text(text,tokenizer,limit):
    special=tokenizer.num_special_tokens_to_add(pair=False)
    allowed=limit-special
    if allowed<=0: raise ValueError('Invalid model token budget')
    encoded=tokenizer(text,add_special_tokens=False,truncation=False,return_offsets_mapping=True)
    offsets=encoded['offset_mapping']; before=len(offsets)
    budgeted=text if before<=allowed else text[:offsets[allowed-1][1]]
    after=len(tokenizer(budgeted,add_special_tokens=False,truncation=False)['input_ids'])
    if after>allowed or not re.search(r'\w',budgeted): raise ValueError('Invalid or empty budgeted text')
    return budgeted,{'content_tokens':before,'total_tokens_with_special':before+special,'retained_content_tokens':after,'discarded_content_tokens':before-after,'truncated':before>allowed,'characters_before':len(text),'characters_after':len(budgeted)}


def rank_indices(scores):
    scores=np.asarray(scores,dtype=np.float64)
    if scores.ndim!=2 or not np.isfinite(scores).all(): raise ValueError('Non-finite or invalid score matrix')
    # Candidate IDs are sorted ascending, so stable ties reproduce _sorted.
    return np.argsort(-scores,axis=1,kind='stable').astype(np.uint16)


def rank_matrices(tfidf,hybrid,texts,queries):
    if list(hybrid.weights)!=[.65,.25,.10]: raise ValueError('Unexpected hybrid weights')
    if any(hybrid.directions[x].str.strip().ne('').any() for x in ('skills','topics')): raise ValueError('Hybrid fast path requires unavailable candidate tags')
    lexical=cosine_similarity(tfidf.vectorizer.transform(texts),tfidf.matrix)
    semantic=np.asarray([np.asarray(hybrid.embeddings @ q,dtype=float) for q in queries])
    clipped=np.maximum(semantic,0.0)
    mixed=hybrid.weights[0]*clipped + hybrid.weights[1]*0.0 + hybrid.weights[2]*0.0
    values={'tfidf':lexical,'semantic':semantic,'hybrid':mixed}
    return {name:(rank_indices(matrix),matrix) for name,matrix in values.items()},clipped


def verify_existing_rankers(tfidf,hybrid,profile,query,matrices,row=0,tolerance=1e-7):
    original=hybrid.score_all
    try:
        hybrid.score_all=lambda _:np.asarray(hybrid.embeddings @ query,dtype=float)
        actual={'tfidf':tfidf.rank(profile,len(tfidf.directions)),
                'semantic':SemanticRanker.rank(hybrid,profile,len(hybrid.directions)),
                'hybrid':hybrid.rank(profile,len(hybrid.directions))}
        ids=list(hybrid.directions.direction_id)
        for model,ranked in actual.items():
            order,scores=matrices[model]
            expected=[ids[int(i)] for i in order[row]]
            if [r.direction_id for r in ranked]!=expected: raise ValueError(model+' fast path ranking differs from existing ranker')
            if not np.allclose([r.score for r in ranked],scores[row,order[row]],rtol=0,atol=tolerance): raise ValueError(model+' fast path score differs from existing ranker')
            if model=='hybrid' and any(r.skill_overlap!=0 or r.interest_overlap!=0 for r in ranked): raise ValueError('Hybrid availability mismatch')
    finally: hybrid.score_all=original


def verify_ranking(indices,scores,candidate_count):
    if indices.shape!=scores.shape or indices.shape[1]!=candidate_count or not np.isfinite(scores).all(): raise ValueError('Invalid ranking dimensions or score')
    expected=np.arange(candidate_count)
    for order,ranked_scores in zip(indices,scores):
        if not np.array_equal(np.sort(order),expected): raise ValueError('Candidate coverage or duplication')
        if np.any(ranked_scores[:-1]<ranked_scores[1:]): raise ValueError('Scores not descending')
        tied=ranked_scores[:-1]==ranked_scores[1:]
        if np.any(order[:-1][tied]>order[1:][tied]): raise ValueError('Unstable tie order')


def write_json(path,value): Path(path).write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')


def write_csv(path,rows,fields):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)


def write_budget_profiles(path,profiles,texts):
    """Serialize the exact common model-facing profile text, deterministically."""
    import gzip,io
    if len(profiles)!=len(texts): raise ValueError('Budgeted profile count mismatch')
    with Path(path).open('wb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,filename='') as compressed:
            with io.TextIOWrapper(compressed,encoding='utf-8',newline='') as f:
                writer=csv.writer(f,lineterminator='\n');writer.writerow(['profile_id','background','interests','skills','previous_projects','preferences'])
                for pid,text in zip(profiles.profile_id,texts):writer.writerow([pid,text,'','','',''])
