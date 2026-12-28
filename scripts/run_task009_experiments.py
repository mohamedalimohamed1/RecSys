#!/usr/bin/env python3
"""Run semantic inference and descriptive comparisons, never relevance evaluation."""
import csv
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from researchpath.data import profile_text,direction_text
from researchpath.recommendation.pipeline import SemanticPipeline,load_inputs
from researchpath.recommendation.profiles import user_profile
from researchpath.recommendation.dataset_adapter import sha256

MODEL='sentence-transformers/all-MiniLM-L6-v2'

def comparison(semantic, lexical):
    left=[x['direction_id'] for x in lexical];right=[x['direction_id'] for x in semantic]
    return {'top3_overlap':len(set(left[:3]) & set(right[:3])), 'top5_overlap':len(set(left[:5]) & set(right[:5])),
            'top1_agreement':bool(left and right and left[0]==right[0]),
            'tfidf_top1':left[0] if left else None,'semantic_top1':right[0] if right else None}

def main():
    import argparse
    import torch
    import sentence_transformers
    from huggingface_hub import snapshot_download
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task009_semantic_v2')
    args=parser.parse_args();out=args.output_dir.resolve()
    for path in [ROOT/'data',ROOT/'agentGuide',ROOT/'Reports',ROOT/'outputs/task008_tfidf_v2']:
        path=path.resolve()
        if out==path or path in out.parents:raise ValueError('Output directory is protected')
    if out.exists():raise FileExistsError('Output directory exists; use a new version')
    source=ROOT/'data/model_ready/dataset_v1_task007'; prior=ROOT/'outputs/task008_tfidf_v2'
    profiles,directions,evidence,manifest=load_inputs(source)
    prior_summary=json.loads((prior/'experiment_summary.json').read_text(encoding='utf-8'))
    for name in ('profiles.csv','directions.csv','direction_evidence.csv'):
        if prior_summary['input_sha256'][name]!=manifest['output_sha256'][name]:raise ValueError('Task 008 input hash mismatch')
    baseline={}
    with (prior/'recommendations.csv').open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):baseline.setdefault(row['profile_id'],[]).append(row)
    if set(baseline)!=set(profiles.profile_id) or any(len(x)!=5 for x in baseline.values()):raise ValueError('Task 008 profiles or Top-5 rows differ')
    example_path=ROOT/'tests/fixtures/task008_constructed_profiles.json'
    if prior_summary['constructed_fixture_sha256']!=sha256(example_path):raise ValueError('Task 008 constructed profiles changed')
    example_records=json.loads(example_path.read_text(encoding='utf-8'))
    prior_examples={x['profile_id']:x for x in json.loads((prior/'constructed_examples.json').read_text(encoding='utf-8'))}
    torch.set_num_threads(1)
    start=time.perf_counter();pipe=SemanticPipeline(directions,evidence);load_elapsed=time.perf_counter()-start
    model=pipe.ranker.model; maximum=model.max_seq_length
    def token_count(text):return len(model.tokenizer(text, truncation=False, add_special_tokens=True)['input_ids'])
    lengths={'profiles':{str(row['profile_id']):token_count(profile_text(row)) for _,row in profiles.iterrows()},
             'directions':{str(row['direction_id']):token_count(direction_text(row)) for _,row in directions.iterrows()}}
    start=time.perf_counter();results=[pipe.recommend(row,5) for _,row in profiles.iterrows()]; inference_elapsed=time.perf_counter()-start
    examples=[pipe.recommend(user_profile(row),5) for row in example_records]
    long_profile=user_profile({'profile_id':'constructed-long','interests':['robotics '*1000]})
    long_tokens=token_count(profile_text(long_profile)); long_result=pipe.recommend(long_profile,3)
    rows=[{'status':result['status'],'model':'semantic',**row} for result in results for row in result['recommendations']]
    scores=np.array([r['score'] for r in rows]);frequency=Counter(r['title'] for r in rows)
    comparisons=[]
    for result in results:
        lex=baseline[result['profile_id']];value=comparison(result['recommendations'],lex)
        comparisons.append({'profile_id':result['profile_id'],'tfidf_status':lex[0]['status'],**value})
    example_comparisons={x['profile_id']:{'tfidf':prior_examples[x['profile_id']]['recommendations'][:5], 'semantic':x['recommendations'][:5]} for x in examples}
    snapshot=Path(snapshot_download(MODEL,local_files_only=True));revision=snapshot.name
    summary={'model':MODEL,'resolved_revision':revision,'sentence_transformers_version':sentence_transformers.__version__,
             'torch_version':torch.__version__,'python_version':platform.python_version(),'device':str(model.device),
             'embedding_dimension':model.get_sentence_embedding_dimension(),'normalized_embeddings':True,'max_sequence_length':maximum,
             'dataset':'dataset_v1_task007','dataset_manifest_sha256':sha256(source/'model_data_manifest.json'),
             'input_sha256':{name:manifest['output_sha256'][name] for name in ('profiles.csv','directions.csv','direction_evidence.csv')},
             'baseline_sha256':sha256(prior/'recommendations.csv'),'constructed_fixture_sha256':sha256(example_path),
             'text_fields':{'profile':['background','interests','skills','previous_projects','preferences'],'direction':['title','description','methods','skills','topics']},
             'direction_order':list(directions.direction_id),'tie_break':'descending cosine, then ascending direction ID','top_k':[3,5],
             'profiles_total':len(profiles),'profiles_processed':sum(x['status']=='ranked' for x in results),'invalid_or_empty':sum(x['status']!='ranked' for x in results),
             'recommendations_top5':len(rows),'recommendations_top3':sum(min(3,len(x['recommendations'])) for x in results),
             'score_distribution':{'min':float(scores.min()),'median':float(np.median(scores)),'mean':float(scores.mean()),'max':float(scores.max())},
             'top5_frequency':dict(sorted(frequency.items(),key=lambda x:(-x[1],x[0]))),'directions_without_top5':len(directions)-len(frequency),
             'top3_overlap_mean':float(np.mean([x['top3_overlap'] for x in comparisons])),'top5_overlap_mean':float(np.mean([x['top5_overlap'] for x in comparisons])),
             'top1_agreement_count':sum(x['top1_agreement'] for x in comparisons),'top1_changed_count':sum(not x['top1_agreement'] for x in comparisons),
             'zero_lexical_match_profiles':[x for x in comparisons if x['tfidf_status']=='no_lexical_match'],
             'truncation':{'profiles_exceeding_limit':sum(x>maximum for x in lengths['profiles'].values()),'directions_exceeding_limit':sum(x>maximum for x in lengths['directions'].values()),'max_profile_tokens':max(lengths['profiles'].values()),'max_direction_tokens':max(lengths['directions'].values()),'constructed_long_tokens':long_tokens,'constructed_long_status':long_result['status']},
             'execution_failures':0,'interpretation':'Descriptive retrieval comparison only; no independent relevance judgments or quality metrics.'}
    out.mkdir(parents=True)
    fields=['profile_id','model','status','rank','direction_id','title','description','score','methods','skills','explanation','supporting_publications','publication_evidence_status']
    with (out/'recommendations.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,list) else v for k,v in row.items()})
    data={'experiment_summary.json':summary,'comparison.json':comparisons,'constructed_examples.json':examples,'constructed_comparison.json':example_comparisons,
          'timing.json':{'first_model_load_and_direction_encoding_seconds':load_elapsed,'profile_encoding_ranking_and_result_assembly_seconds':inference_elapsed}}
    for name,value in data.items():(out/name).write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    (out/'README.md').write_text('# Semantic retrieval experiment\n\nDescriptive only: semantic similarity does not establish relevance or suitability. OAG interests are inputs, not independent judgments. Candidate publications are machine-screened and unverified. timing.json varies between runs. Inputs longer than the recorded maximum are truncated by the pretrained model.\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
