#!/usr/bin/env python3
"""Run the fixed-weight hybrid and descriptive three-model comparisons."""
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
from researchpath.recommendation.pipeline import HybridPipeline,TFIDFPipeline,load_inputs
from researchpath.recommendation.models.base import _sorted
from researchpath.recommendation.profiles import user_profile
from researchpath.recommendation.dataset_adapter import sha256


def overlap(left,right):
    return {'top1_agree':left[0]==right[0], 'top3_overlap':len(set(left[:3])&set(right[:3])), 'top5_overlap':len(set(left[:5])&set(right[:5]))}

def distribution(values):
    a=np.asarray(values,dtype=float)
    return {'min':float(a.min()),'median':float(np.median(a)),'mean':float(a.mean()),'max':float(a.max()),'zero_count':int((a==0).sum())}

def main():
    import argparse,torch,sentence_transformers
    from huggingface_hub import snapshot_download
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task010_hybrid_v1');args=parser.parse_args()
    out=args.output_dir.resolve()
    for protected in [ROOT/'data',ROOT/'agentGuide',ROOT/'Reports',ROOT/'outputs/task008_tfidf_v2',ROOT/'outputs/task009_semantic_v2']:
        p=protected.resolve()
        if out==p or p in out.parents:raise ValueError('Output directory is protected')
    if out.exists():raise FileExistsError('Output directory exists; choose a new version')
    source=ROOT/'data/model_ready/dataset_v1_task007';tfdir=ROOT/'outputs/task008_tfidf_v2';semdir=ROOT/'outputs/task009_semantic_v2'
    profiles,directions,evidence,manifest=load_inputs(source)
    summaries=[json.loads((p/'experiment_summary.json').read_text(encoding='utf-8')) for p in (tfdir,semdir)]
    for summary in summaries:
        if any(summary['input_sha256'][n]!=manifest['output_sha256'][n] for n in ('profiles.csv','directions.csv','direction_evidence.csv')):raise ValueError('Prior experiment input hashes differ')
    fixture=ROOT/'tests/fixtures/task008_constructed_profiles.json'
    if any(s['constructed_fixture_sha256']!=sha256(fixture) for s in summaries):raise ValueError('Constructed profile fixture changed')
    def prior_rows(directory):
        result={}
        with (directory/'recommendations.csv').open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):result.setdefault(row['profile_id'],[]).append(row)
        if set(result)!=set(profiles.profile_id) or any(len(x)!=5 for x in result.values()):raise ValueError('Prior experiment profile set or top-k differs')
        return result
    prior_tf=prior_rows(tfdir);prior_sem=prior_rows(semdir)
    torch.set_num_threads(1);start=time.perf_counter();pipe=HybridPipeline(directions,evidence);tfidf=TFIDFPipeline(directions,evidence);load_seconds=time.perf_counter()-start
    model=pipe.ranker.model;revision=Path(snapshot_download('sentence-transformers/all-MiniLM-L6-v2',local_files_only=True)).name
    if revision!=summaries[1]['resolved_revision']:raise ValueError('Model revision differs from Task 009')
    records=[];comparisons=[];displacements=[];ties=0;ties_at_top5_boundary=0;all_results=[]
    start=time.perf_counter()
    for _,profile in profiles.iterrows():
        pid=profile['profile_id'];result=pipe.recommend(profile,11);all_results.append(result)
        if result['status']!='ranked':continue
        all_h=result['recommendations'];all_t=tfidf.ranker.rank(profile,11);all_s=_sorted(pipe.ranker.directions,pipe.ranker.score_all(profile),11)
        h=[x['direction_id'] for x in all_h];t=[x.direction_id for x in all_t];s=[x.direction_id for x in all_s]
        if t[:5]!=[x['direction_id'] for x in prior_tf[pid]] or s[:5]!=[x['direction_id'] for x in prior_sem[pid]]:raise ValueError(f'Baseline rankings differ for {pid}')
        if any(abs(x.score-float(y['score']))>1e-6 for x,y in zip(all_s[:5],prior_sem[pid])):raise ValueError(f'Semantic scores differ for {pid}')
        scores=[x['score'] for x in all_h];ties+=int(len(set(scores))<len(scores));ties_at_top5_boundary+=int(scores[4]==scores[5])
        records.extend(all_h[:5]);item={'profile_id':pid,'tfidf_status':prior_tf[pid][0]['status'],'tfidf_top1':t[0],'semantic_top1':s[0],'hybrid_top1':h[0]}
        for key,a,b in [('tfidf_semantic',t,s),('tfidf_hybrid',t,h),('semantic_hybrid',s,h)]:item[key]=overlap(a,b)
        comparisons.append(item)
        for did in h:
            tr=t.index(did)+1;sr=s.index(did)+1;hr=h.index(did)+1
            displacements.append({'profile_id':pid,'direction_id':did,'tfidf_rank':tr,'semantic_rank':sr,'hybrid_rank':hr,'hybrid_minus_tfidf':hr-tr,'hybrid_minus_semantic':hr-sr})
    execution_seconds=time.perf_counter()-start
    examples=[pipe.recommend(user_profile(r),5) for r in json.loads(fixture.read_text(encoding='utf-8'))]
    extra=ROOT/'tests/fixtures/task010_constructed_cases.json';cases=[pipe.recommend(user_profile(r),5) for r in json.loads(extra.read_text(encoding='utf-8'))]
    previous={}
    for name,directory in [('tfidf',tfdir),('semantic',semdir)]:previous[name]={x['profile_id']:x for x in json.loads((directory/'constructed_examples.json').read_text(encoding='utf-8'))}
    example_comparison={x['profile_id']:{'hybrid':x['recommendations'],'tfidf':previous['tfidf'][x['profile_id']]['recommendations'],'semantic':previous['semantic'][x['profile_id']]['recommendations']} for x in examples}
    freq=Counter(x['title'] for x in records);pairs={}
    for name in ('tfidf_semantic','tfidf_hybrid','semantic_hybrid'):
        agree=sum(x[name]['top1_agree'] for x in comparisons)
        pairs[name]={'top1_agree':agree,'top1_agreement_percent':100*agree/len(comparisons),'top1_changed':len(comparisons)-agree,'top3_overlap_mean':float(np.mean([x[name]['top3_overlap'] for x in comparisons])),'top5_overlap_mean':float(np.mean([x[name]['top5_overlap'] for x in comparisons]))}
    component_names=['score','semantic_score','skill_overlap','interest_overlap']
    summary={'model':'profile_aware_hybrid','model_identifier':'sentence-transformers/all-MiniLM-L6-v2','model_revision':revision,'device':str(model.device),'embedding_dimension':model.get_sentence_embedding_dimension(),'normalized_embeddings':True,
             'sentence_transformers_version':sentence_transformers.__version__,'torch_version':torch.__version__,'python_version':platform.python_version(),
             'dataset_version':'dataset_v1_task007','dataset_manifest_sha256':sha256(source/'model_data_manifest.json'),'input_sha256':{n:manifest['output_sha256'][n] for n in ('profiles.csv','directions.csv','direction_evidence.csv')},
             'prior_results_sha256':{'tfidf':sha256(tfdir/'recommendations.csv'),'semantic':sha256(semdir/'recommendations.csv')},'constructed_fixture_sha256':sha256(fixture),'additional_cases_fixture_sha256':sha256(extra),
             'weights':{'semantic':0.65,'skills':0.25,'interests':0.10},'component_definitions':{'semantic':'normalized embedding dot product clipped below at zero','skills':'exact matched profile skill tags / direction prerequisite tags','interests':'exact matched profile interest tags / direction topic tags'},
             'missing_policy':'Fixed weights: unavailable skill and interest inputs score zero, identified as unavailable; no weight redistribution.',
             'text_fields':summaries[1]['text_fields'],'tie_break':'descending score, ascending direction ID','direction_order':list(directions.direction_id),'evidence_policy':'direct candidates only, no identity flag; machine-screened unverified; excluded from scoring',
             'profiles_total':len(profiles),'profiles_processed':len(comparisons),'insufficient_profiles':sum(x['status']!='ranked' for x in all_results),'execution_failures':0,'direction_count':len(directions),'top_k':[3,5],'top5_rows':len(records),'top3_rows':sum(min(3,len(x['recommendations'])) for x in all_results),
             'profile_attribute_available':{k:int(profiles[k].str.strip().ne('').sum()) for k in ('interests','skills','background','previous_projects','preferences')},
             'top5_component_distributions':{n:distribution([x[n] for x in records]) for n in component_names},
             'all_candidates_component_distributions':{n:distribution([row[n] for result in all_results for row in result['recommendations']]) for n in component_names},
             'top5_skill_status':dict(Counter(x['skill_status'] for x in records)),'top5_interest_status':dict(Counter(x['interest_status'] for x in records)),
             'top5_direction_frequency':dict(sorted(freq.items(),key=lambda x:(-x[1],x[0]))),'profiles_with_any_exact_score_tie':ties,'profiles_tied_at_top5_boundary':ties_at_top5_boundary,
             'pairwise_comparisons':pairs,'zero_lexical_match_cases':[x for x in comparisons if x['tfidf_status']=='no_lexical_match'],
             'interpretation':'Descriptive comparisons only; no independent relevance judgments or quality metrics.'}
    out.mkdir(parents=True)
    fields=list(records[0])
    with (out/'recommendations.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for row in records:writer.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    with (out/'rank_displacements.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(displacements[0]),lineterminator='\n');writer.writeheader();writer.writerows(displacements)
    for name,value in {'experiment_summary.json':summary,'comparison.json':comparisons,'constructed_examples.json':examples,'additional_cases.json':cases,'constructed_comparison.json':example_comparison,'timing.json':{'initialization_seconds':load_seconds,'profile_ranking_and_comparison_seconds':execution_seconds}}.items():
        (out/name).write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    (out/'README.md').write_text('# Task 010 hybrid descriptive analysis\n\nWeights are fixed and provisional. Missing attributes yield numeric zero but are marked unavailable; no weights are redistributed. Publication candidates remain machine-screened and unverified. Model comparisons are descriptive, not quality evaluation. Timing varies.\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
