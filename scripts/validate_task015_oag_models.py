#!/usr/bin/env python3
"""Independently validate saved Task 015 rankings without accessing references."""
import argparse,csv,gzip,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.benchmarks.oag_interest_inference import sha,verify_ranking,load_inference_inputs
from researchpath.data import profile_text


def validate(output,benchmark):
    out=Path(output); exp=json.loads((out/'manifests/experiment_manifest.json').read_text(encoding='utf-8'))
    if exp['status']!='complete' or exp['reference_labels_used'] is not False: raise ValueError('Incomplete or non-isolated run')
    if sha(benchmark/'manifest.json')!=exp['dataset_manifest_sha256']:raise ValueError('Dataset manifest changed')
    for path,h in exp['outputs_sha256'].items():
        if sha(out/path)!=h:raise ValueError('Output hash mismatch: '+path)
    with (out/'diagnostics/profile_token_lengths.csv').open(encoding='utf-8',newline='') as f: token_rows=list(csv.DictReader(f))
    token_map={(r['split'],r['representation'],r['profile_id']):r for r in token_rows}
    if len(token_map)!=len(token_rows):raise ValueError('Duplicate token diagnostics')
    results={};by_split={}
    for split in ('validation','heldout'):
      for rep in ('masked','original_titles'):
        profiles,candidates,_=load_inference_inputs(benchmark,split,rep)
        expected_ids=np.asarray(profiles.profile_id.tolist()); candidate_ids=np.asarray(candidates.direction_id.tolist()); labels=dict(zip(candidate_ids,candidates.title))
        if split in by_split and not np.array_equal(by_split[split],expected_ids):raise ValueError('Representation profile mismatch')
        by_split[split]=expected_ids
        d=out/split/rep
        with gzip.open(d/'profiles_budgeted.csv.gz','rt',encoding='utf-8',newline='') as f: budgets=list(csv.DictReader(f))
        if len(budgets)!=len(profiles):raise ValueError('Budgeted profile count mismatch')
        for (_,row),budget in zip(profiles.iterrows(),budgets):
            info=token_map[(split,rep,row.profile_id)];text=profile_text(row)
            if budget['profile_id']!=row.profile_id or budget['background']!=text[:int(info['characters_after'])] or any(budget[x] for x in ('interests','skills','previous_projects','preferences')): raise ValueError('Budgeted profile differs from declared source prefix')
        for model in ('tfidf','semantic','hybrid'):
            with np.load(d/(model+'_full.npz'),allow_pickle=False) as archive:
                ids=archive['profile_ids'];items=archive['candidate_ids'];order=archive['candidate_index'];scores=archive['scores']
                if not np.array_equal(ids,expected_ids) or not np.array_equal(items,candidate_ids):raise ValueError('Profile or candidate mismatch')
                verify_ranking(order,scores,len(candidate_ids))
                if model=='hybrid' and not np.allclose(scores,.65*archive['semantic_component'],atol=1e-12,rtol=0):raise ValueError('Hybrid scores differ')
                for k in (3,5):
                    with (d/(model+'_top'+str(k)+'.csv')).open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
                    if len(rows)!=len(ids)*k:raise ValueError('Incorrect top-k row count')
                    for pos,r in enumerate(rows):
                        i,j=divmod(pos,k);candidate=items[int(order[i,j])]
                        if r['profile_id']!=ids[i] or int(r['rank'])!=j+1 or r['interest_id']!=candidate or r['source_label']!=labels[candidate] or float(r['score'])!=scores[i,j]:raise ValueError('Top-k is not full-ranking prefix')
            results[split+'/'+rep+'/'+model]={'profiles':len(ids),'candidates':len(items),'rows':len(ids)*len(items),'top3_rows':len(ids)*3,'top5_rows':len(ids)*5}
    if set(by_split['validation']) & set(by_split['heldout']):raise ValueError('Profile overlap between splits')
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task015_oag_models_v1');p.add_argument('--benchmark-dir',type=Path,default=ROOT/'data/benchmarks/oag_interest_v1');a=p.parse_args()
    print(json.dumps(validate(a.output_dir,a.benchmark_dir),indent=2))
if __name__=='__main__':main()
