"""Label-independent, provenance-preserving title views for Task 017."""
import csv,hashlib,re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from researchpath.benchmarks.oag_interest import mask,mask_pattern


def title_key(text,seed=17017):
    return hashlib.sha256((str(seed)+'\0'+text).encode('utf-8')).hexdigest()


def surviving_titles(path,profile_ids):
    wanted=set(profile_ids);result=defaultdict(list);seen=defaultdict(set)
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            pid=r['profile_id']
            if pid not in wanted or r['exclusion_reason']:continue
            title=r['normalized_title'];key=r['overlap_key'];position=int(r['source_title_position'])
            if not title or not key or key in seen[pid]:raise ValueError('Empty or duplicate retained source title')
            seen[pid].add(key);result[pid].append({'title':title,'position':position,'overlap_key':key})
    if set(result)!=wanted:raise ValueError('Profile missing all retained title records')
    return dict(result)


def title_views(entries,vocabulary,limit=12,seed=17017):
    if limit<1:raise ValueError('Title limit must be positive')
    pattern=mask_pattern(vocabulary);cache={};views={};diagnostics=[]
    for pid in sorted(entries):
        records=sorted(entries[pid],key=lambda x:(x['title'].casefold(),x['title'],x['position']));candidates=[];full={'masked':[],'original_titles':[]}
        for record in records:
            original=record['title']
            if original not in cache:cache[original]=mask(original,pattern)[0]
            masked=cache[original]
            full['original_titles'].append(original);full['masked'].append(masked)
            if re.search(r'\w',original) and re.search(r'\w',masked):
                candidates.append({**record,'masked':masked,'original_titles':original})
        chosen=sorted(candidates,key=lambda x:(title_key(x['title'],seed),x['title'],x['position']))[:limit]
        if not chosen:raise ValueError('No eligible nonempty title after masking: '+pid)
        views[pid]={'full':full,'selected':chosen}
        diagnostics.append({'profile_id':pid,'retained_title_count':len(records),'selectable_title_count':len(candidates),'selected_title_count':len(chosen)})
    return views,diagnostics


def training_popularity(assignment_rows,reference_rows,candidate_ids):
    candidates=list(candidate_ids);universe=set(candidates)
    if not universe or len(universe)!=len(candidates):raise ValueError('Invalid candidate universe')
    train={r['profile_id'] for r in assignment_rows if r['split']=='train'}
    if not train:raise ValueError('No training profiles')
    counts=Counter();coverage=Counter();seen=set()
    for r in reference_rows:
        if r['profile_id'] not in train:continue
        cid=r['interest_id']
        if cid not in universe or r['annotation_status']!='source_observed' or (r['profile_id'],cid) in seen:raise ValueError('Invalid or duplicate training annotation')
        seen.add((r['profile_id'],cid));counts[cid]+=1;coverage[r['profile_id']]+=1
    if set(coverage)!=train or any(x!=3 for x in coverage.values()):raise ValueError('Incomplete training annotations')
    ordering=sorted(candidates,key=lambda c:(-counts[c],c))
    return ordering,counts


def normalized_mean(embeddings):
    vectors=np.asarray(embeddings,dtype=np.float64)
    if vectors.ndim!=2 or not len(vectors) or not np.isfinite(vectors).all():raise ValueError('Invalid or empty title embeddings')
    norms=np.linalg.norm(vectors,axis=1)
    if not np.allclose(norms,1.,atol=1e-5,rtol=0):raise ValueError('Title embeddings are not normalized')
    avg=vectors.mean(axis=0);length=np.linalg.norm(avg)
    if not np.isfinite(length) or length<=1e-12:raise ValueError('Zero-norm pooled embedding')
    return avg/length


def score_order(matrix):
    matrix=np.asarray(matrix,dtype=float)
    if matrix.ndim!=2 or not np.isfinite(matrix).all():raise ValueError('Invalid scores')
    return np.argsort(-matrix,axis=1,kind='stable').astype(np.uint16)
