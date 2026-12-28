#!/usr/bin/env python3
"""Independently recheck saved Task 016 per-profile metrics and aggregates."""
import argparse,csv,hashlib,json,math,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def rows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def close(a,b):return math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-12)

def verify(output,benchmark,rankings):
    manifest=json.loads((output/'manifests/evaluation_manifest.json').read_text(encoding='utf-8'))
    for name,h in manifest['output_sha256'].items():
        if sha(output/name)!=h:raise ValueError('Evaluation output changed: '+name)
    sources=manifest['source_hashes']
    for path,key in [(benchmark/'manifest.json','benchmark_manifest_sha256'),(benchmark/'candidate_interests.csv','candidate_sha256'),(benchmark/'source_label_positives.csv','positive_sha256'),(benchmark/'split_assignments.csv','split_sha256'),(rankings/'manifests/experiment_manifest.json','ranking_manifest_sha256')]:
        if sha(path)!=sources[key]:raise ValueError('Source hash mismatch: '+key)
    observed=defaultdict(set)
    for row in rows(benchmark/'source_label_positives.csv'):
        if row['interest_id'] in observed[row['profile_id']]:raise ValueError('Duplicate positive')
        observed[row['profile_id']].add(row['interest_id'])
    checks=0
    for split in ('validation','heldout'):
     for rep in ('masked','original_titles'):
      d=output/split/rep;per=rows(d/'per_profile_metrics.csv');recovery=rows(d/'primary_recovery_metrics.csv');proxy=rows(d/'annotation_proxy_metrics.csv')
      for model in ('tfidf','semantic','hybrid'):
       rr=[r for r in per if r['model']==model];ids=[r['profile_id'] for r in rr]
       if len(ids)!=len(set(ids)):raise ValueError('Duplicate profile metric')
       path=rankings/split/rep/(model+'_full.npz')
       if sha(path)!=sources['ranking_sha256'][split+'/'+rep+'/'+model]:raise ValueError('Ranking changed')
       with np.load(path,allow_pickle=False) as z:
        profile_ids=z['profile_ids'];candidate_ids=z['candidate_ids'];candidate_index=z['candidate_index']
        if ids!=profile_ids.tolist():raise ValueError('Metric rows do not align to rankings')
        for i,row in enumerate(rr):
         positives=observed[row['profile_id']];ranking=candidate_ids[candidate_index[i,:5]].tolist()
         if not positives or len(positives)!=int(row['observed_positives']):raise ValueError('Invalid positive denominator')
         for k in (3,5):
          hit=[int(x in positives) for x in ranking[:k]];count=sum(hit);dcg=sum(v/math.log2(j+2) for j,v in enumerate(hit));ideal=sum(1/math.log2(j+2) for j in range(min(k,len(positives))))
          checks_to_make={f'hits_at_{k}':count,f'recovery_at_{k}':count/len(positives),f'hit_rate_at_{k}':int(count>0),f'proxy_precision_at_{k}':count/k,f'proxy_recall_at_{k}':count/len(positives),f'proxy_ndcg_at_{k}':dcg/ideal}
          if any(not close(row[name],v) for name,v in checks_to_make.items()):raise ValueError('Per-profile arithmetic mismatch')
         checks+=1
       rec=next(r for r in recovery if r['model']==model);pr=next(r for r in proxy if r['model']==model)
       if int(rec['profiles'])!=len(rr) or int(rec['observed_positives'])!=sum(int(r['observed_positives']) for r in rr):raise ValueError('Aggregate counts mismatch')
       for k in (3,5):
        hits=sum(int(r[f'hits_at_{k}']) for r in rr);total=sum(int(r['observed_positives']) for r in rr)
        if int(rec[f'recovered_positives_at_{k}'])!=hits or not close(rec[f'recovery_at_{k}_macro'],sum(float(r[f'recovery_at_{k}']) for r in rr)/len(rr)) or not close(rec[f'recovery_at_{k}_micro'],hits/total):raise ValueError('Recovery aggregate mismatch')
        for metric in ('proxy_precision','proxy_recall','proxy_ndcg'):
         col=f'{metric}_at_{k}'
         if not close(pr[col],sum(float(r[col]) for r in rr)/len(rr)):raise ValueError('Proxy aggregate mismatch')
    return {'ranking_sets':12,'per_profile_metric_rows_checked':checks,'source_hashes':'matched','annotation_semantics':'unmentioned labels remain unjudged'}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task016_oag_evaluation_v1');p.add_argument('--benchmark-dir',type=Path,default=ROOT/'data/benchmarks/oag_interest_v1');p.add_argument('--rankings-dir',type=Path,default=ROOT/'outputs/task015_oag_models_v1');a=p.parse_args()
 print(json.dumps(verify(a.output_dir,a.benchmark_dir,a.rankings_dir),indent=2))
if __name__=='__main__':main()
