#!/usr/bin/env python3
"""Evaluate saved OAG rankings against partial source annotations; never infer models."""
import argparse,csv,json,math,platform,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.benchmarks.oag_interest_references import load_observed_interest_references
from researchpath.benchmarks.oag_interest_inference import sha,verify_ranking
from researchpath.evaluation.oag_partial_labels import observed_metrics,aggregate,paired_bootstrap

MODELS=('tfidf','semantic','hybrid'); SPLITS=('validation','heldout'); REPS=('masked','original_titles')
METRICS=('recovery_at_3','recovery_at_5','proxy_ndcg_at_3','proxy_ndcg_at_5','proxy_precision_at_3','proxy_precision_at_5','proxy_recall_at_3','proxy_recall_at_5')
PAIRS=(('tfidf','semantic'),('tfidf','hybrid'),('semantic','hybrid'))
ASSUMPTION='Recorded source positives count as hits; unannotated candidates receive zero gain for proxy arithmetic only and remain unjudged.'


def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def save_csv(path,records,fields=None):
    if not records and fields is None:raise ValueError('Cannot infer empty CSV schema: '+str(path))
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)


def save_json(path,obj):Path(path).write_text(json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def audit_sources(benchmark,ranking_dir):
    benchmark=Path(benchmark);ranking_dir=Path(ranking_dir)
    bm=json.loads((benchmark/'manifest.json').read_text(encoding='utf-8'));rm=json.loads((ranking_dir/'manifests/experiment_manifest.json').read_text(encoding='utf-8'))
    if rm['status']!='complete' or rm['reference_labels_used'] is not False or sha(benchmark/'manifest.json')!=rm['dataset_manifest_sha256']:raise ValueError('Benchmark/ranking manifest mismatch')
    for name,h in bm['output_sha256'].items():
        if sha(benchmark/name)!=h:raise ValueError('Benchmark file hash mismatch: '+name)
    for name,h in rm['outputs_sha256'].items():
        if sha(ranking_dir/name)!=h:raise ValueError('Ranking artifact hash mismatch: '+name)
    candidates=rows(benchmark/'candidate_interests.csv');ids=[r['interest_id'] for r in candidates]
    if len(ids)!=789 or len(set(ids))!=789 or bm['output_sha256']['candidate_interests.csv']!='f87ca261675904ddf7855c1c7e00ad3caac98bf82f2f16875e2846644d2d9023':raise ValueError('Candidate universe differs from Task 014')
    candidate_map={r['interest_id']:r['source_label'] for r in candidates}
    assignments=rows(benchmark/'split_assignments.csv');pids=[r['profile_id'] for r in assignments]
    if len(pids)!=len(set(pids)) or len({r['source_key'] for r in assignments})!=len(pids):raise ValueError('Duplicate assignment')
    splitids={s:sorted(r['profile_id'] for r in assignments if r['split']==s) for s in ('train',*SPLITS)}
    if {s:len(v) for s,v in splitids.items()}!=bm['split_counts']:raise ValueError('Split counts differ')
    ref=load_observed_interest_references(benchmark).to_dict('records');positives=defaultdict(list)
    for r in ref:
        if r['profile_id'] not in pids or r['interest_id'] not in candidate_map or candidate_map[r['interest_id']]!=r['source_label']:raise ValueError('Unknown or mismatched reference')
        positives[r['profile_id']].append(r['interest_id'])
    if len(ref)!=bm['positive_count'] or set(positives)!=set(pids) or any(len(v)!=3 or len(set(v))!=3 for v in positives.values()):raise ValueError('Invalid observed-positive coverage')
    source={'benchmark_manifest_sha256':sha(benchmark/'manifest.json'),'ranking_manifest_sha256':sha(ranking_dir/'manifests/experiment_manifest.json'),
        'candidate_sha256':sha(benchmark/'candidate_interests.csv'),'positive_sha256':sha(benchmark/'source_label_positives.csv'),
        'split_sha256':sha(benchmark/'split_assignments.csv'),'profile_metadata_sha256':sha(benchmark/'profile_metadata.csv'),
        'task015_token_diagnostics_sha256':sha(ranking_dir/'diagnostics/profile_token_lengths.csv'),
        'ranking_sha256':{s+'/'+r+'/'+model:sha(ranking_dir/s/r/(model+'_full.npz')) for s in SPLITS for r in REPS for model in MODELS},
        'source_positive_semantics':'source_observed; all other labels unjudged','task014_source_sha256':bm['source_sha256']}
    return candidate_map,splitids,positives,source


def read_rankings(path,profiles,candidate_map):
    with np.load(path,allow_pickle=False) as z:
        required={'profile_ids','candidate_ids','candidate_index','scores'}
        if not required<=set(z.files):raise ValueError('Missing ranking arrays')
        p=z['profile_ids'];c=z['candidate_ids'];order=z['candidate_index'];scores=z['scores']
        if list(p)!=profiles or len(set(p))!=len(p) or len(c)!=len(candidate_map) or len(set(c))!=len(c) or set(c)!=set(candidate_map):raise ValueError('Ranking profile or candidate universe mismatch')
        if list(c)!=sorted(c) or not np.issubdtype(order.dtype,np.integer) or order.shape!=(len(p),len(c)):raise ValueError('Invalid canonical order or index shape')
        verify_ranking(order,scores,len(c))
        semantic=z['semantic_component'].copy() if 'semantic_component' in z.files else None
        return {'profiles':p.copy(),'candidates':c.copy(),'order':order.copy(),'scores':scores.copy(),'semantic_component':semantic}


def compare_hybrid(semantic,hybrid):
    if not np.array_equal(semantic['profiles'],hybrid['profiles']) or not np.array_equal(semantic['candidates'],hybrid['candidates']):raise ValueError('Hybrid and semantic candidate alignment differs')
    so=semantic['order'];ho=hybrid['order'];n,w=so.shape
    sem_positions=np.argsort(so,axis=1);hyb_positions=np.argsort(ho,axis=1)
    sem_scores=np.take_along_axis(semantic['scores'],sem_positions,axis=1);hyb_scores=np.take_along_axis(hybrid['scores'],hyb_positions,axis=1)
    if not np.allclose(hyb_scores,.65*np.maximum(sem_scores,0),atol=1e-12,rtol=0):raise ValueError('Hybrid score does not match clipped semantic component')
    shifted=sem_positions!=hyb_positions
    if np.any(shifted & (sem_scores>0)):raise ValueError('Positive semantic scores changed full-rank positions')
    return [{'profile_id':semantic['profiles'][i],'top3_identical':bool(np.array_equal(so[i,:3],ho[i,:3])),
        'top5_identical':bool(np.array_equal(so[i,:5],ho[i,:5])), 'full_identical':bool(np.array_equal(so[i],ho[i])),
        'changed_candidate_positions':int(shifted[i].sum()),'max_absolute_rank_displacement':int(np.max(np.abs(sem_positions[i]-hyb_positions[i]))),
        'changed_positions_have_nonpositive_semantic_scores':True} for i in range(n)]


def compute_comparisons(by_model,bootstrap):
    out=[]
    for a,b in PAIRS:
        left=by_model[a];right=by_model[b]
        if [r['profile_id'] for r in left]!=[r['profile_id'] for r in right]:raise ValueError('Unpaired profiles')
        for name in METRICS:
            diff=np.array([x[name]-y[name] for x,y in zip(left,right)]);low,high=paired_bootstrap(diff,bootstrap)
            out.append({'model_a':a,'model_b':b,'metric':name,'direction':'model_a_minus_model_b','profiles':len(diff),'mean_difference':float(diff.mean()),
                'model_a_better':int((diff>0).sum()),'model_b_better':int((diff<0).sum()),'equal':int((diff==0).sum()),
                'bootstrap_resamples':len(bootstrap),'ci_95_lower':low,'ci_95_upper':high})
    return out


def primary_tables(model_rows):
    rec=[];proxy=[]
    for model in MODELS:
        values=model_rows[model];n=len(values);a3=aggregate(values,3);a5=aggregate(values,5)
        rec.append({'model':model,'profiles':n,'observed_positives':a3['observed_positives'],
            'recovery_at_3_macro':a3['macro_recovery'],'recovery_at_5_macro':a5['macro_recovery'],
            'recovery_at_3_micro':a3['micro_recovery'],'recovery_at_5_micro':a5['micro_recovery'],
            'hit_rate_at_3':a3['hit_rate'],'hit_rate_at_5':a5['hit_rate'],
            'recovered_positives_at_3':a3['recovered_positives'],'recovered_positives_at_5':a5['recovered_positives'],
            **{f'profiles_{i}_hits_at_{k}':(a3 if k==3 else a5)[f'profiles_with_{i}_hits'] for k in (3,5) for i in range(4)}})
        proxy.append({'model':model,'profiles':n,**{m:sum(r[m] for r in values)/n for m in METRICS if m.startswith('proxy_')}})
    return rec,proxy


def subgroup(row,kind):
    tokens=int(row['total_tokens_with_special']);source=int(row['source_title_count']);selected=int(row['selected_title_count']);retained=int(row['retained_content_tokens']);fraction=float(row['truncation_fraction'])
    if kind=='truncation':return 'none' if fraction==0 else ('moderate_0_to_0.33' if fraction<=.33 else 'heavy_above_0.33')
    if kind=='token_length':return 'at_most_256' if tokens<=256 else ('257_to_512' if tokens<=512 else 'above_512')
    if kind=='source_title_count':return 'at_most_10' if source<=10 else ('11_to_30' if source<=30 else ('31_to_60' if source<=60 else 'above_60'))
    if kind=='selected_title_count':return 'at_most_10' if selected<=10 else ('11_to_20' if selected<=20 else '21_to_30')
    if kind=='retained_content_tokens':return 'under_5' if retained<5 else 'at_least_5'
    if kind=='tfidf_candidate_feature_match':return 'none' if row['zero_lexical_match']=='true' else 'present'
    raise ValueError('Unknown subgroup')


def figure_report(out, all_metrics,masking,groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=out/'figures';d.mkdir();x=np.arange(3);labels=['TF-IDF','Sentence-BERT','Hybrid']
    values=all_metrics['heldout/masked'];r=[next(v for v in values if v['model']==m) for m in MODELS]
    fig,ax=plt.subplots(figsize=(7,4));ax.bar(x-.18,[a['recovery_at_3_macro'] for a in r],.36,label='Recovery@3');ax.bar(x+.18,[a['recovery_at_5_macro'] for a in r],.36,label='Recovery@5');ax.set_xticks(x,labels);ax.set_ylabel('Macro observed-interest recovery');ax.set_title('Held-out / masked: observed annotations');ax.set_ylim(0,1);ax.legend();fig.tight_layout();fig.savefig(d/'heldout_recovery.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));p=all_metrics['heldout/masked/proxy'];r=[next(v for v in p if v['model']==m) for m in MODELS];ax.bar(x-.18,[a['proxy_ndcg_at_3'] for a in r],.36,label='Proxy NDCG@3');ax.bar(x+.18,[a['proxy_ndcg_at_5'] for a in r],.36,label='Proxy NDCG@5');ax.set_xticks(x,labels);ax.set_ylabel('Macro binary annotation-proxy NDCG');ax.set_ylim(0,1);ax.set_title('Held-out / masked: annotation proxy');ax.legend();fig.tight_layout();fig.savefig(d/'heldout_proxy_ndcg.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));masked=all_metrics['heldout/masked'];original=all_metrics['heldout/original_titles'];ax.bar(x-.18,[next(v for v in masked if v['model']==m)['recovery_at_5_macro'] for m in MODELS],.36,label='Masked');ax.bar(x+.18,[next(v for v in original if v['model']==m)['recovery_at_5_macro'] for m in MODELS],.36,label='Original titles');ax.set_xticks(x,labels);ax.set_ylabel('Macro observed-interest Recovery@5');ax.set_title('Held-out: representation sensitivity');ax.set_ylim(0,1);ax.legend();fig.tight_layout();fig.savefig(d/'masking_sensitivity.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));g=[r for r in groups if r['split']=='heldout' and r['representation']=='masked' and r['dimension']=='truncation'];names=['none','moderate_0_to_0.33','heavy_above_0.33'];xx=np.arange(3)
    for i,model in enumerate(MODELS):
        vals=[next((r['macro_recovery_at_5'] for r in g if r['model']==model and r['group']==name),float('nan')) for name in names];ax.bar(xx+(i-1)*.23,vals,.23,label=labels[i])
    ax.set_xticks(xx,['None','Moderate','Heavy']);ax.set_ylabel('Macro observed-interest Recovery@5');ax.set_ylim(0,1);ax.set_title('Held-out / masked: truncation groups');ax.legend();fig.tight_layout();fig.savefig(d/'truncation_groups.png',dpi=180);plt.close(fig)


def run(args):
    benchmark=args.benchmark_dir.resolve();ranking_dir=args.rankings_dir.resolve();out=args.output_dir.resolve()
    allowed=(ROOT/'outputs').resolve()
    if out==allowed or allowed not in out.parents:raise ValueError('Output must be a new directory under outputs')
    if out.exists():raise FileExistsError('Output exists; select a new directory')
    candidate_map,splitids,positives,source=audit_sources(benchmark,ranking_dir)
    config={'primary':'heldout/masked','sensitivity':'heldout/original_titles','validation':'separate development diagnostic',
        'metrics':'source-observed Recovery@3/@5 and binary annotation-proxy NDCG, Precision, Recall @3/@5',
        'assumption':ASSUMPTION,'invalid_reference_policy':'reject zero, duplicate, unknown or non-three positives; no silent exclusions',
        'candidate_matching':'exact canonical interest ID','averaging':'per-profile macro and observed-positive micro',
        'bootstrap':{'seed':16016,'resamples':2000,'unit':'source name key','confidence':'95% percentile, NumPy linear quantiles','pairing':'same sampled keys across both sides'},
        'truncation_groups':'none=0; moderate >0 and <=0.33; heavy >0.33',
        'case_policy':'lexicographically smallest pseudonymous profile ID meeting each predeclared condition',
        'rare_label_minimum_observations':10,'no_model_inference':True,'python_version':platform.python_version(),'numpy_version':np.__version__,'pandas_version':pd.__version__,
        'policy_sha256':sha(ROOT/'docs/task016_evaluation_policy.md')}
    if args.validate_only:
        for s in SPLITS:
          for r in REPS:
           for m in MODELS:read_rankings(ranking_dir/s/r/(m+'_full.npz'),splitids[s],candidate_map)
        print('All 12 ranking and reference sets validated; no scores computed.');return
    token_data={(r['split'],r['representation'],r['profile_id']):r for r in rows(ranking_dir/'diagnostics/profile_token_lengths.csv')}
    metadata={r['profile_id']:r for r in rows(benchmark/'profile_metadata.csv')}
    out.mkdir(parents=True);(out/'manifests').mkdir();(out/'analysis').mkdir()
    save_json(out/'manifests/evaluation_config.json',config);save_json(out/'manifests/source_hashes.json',source)
    indices={s:np.random.default_rng(16016).integers(0,len(splitids[s]),size=(2000,len(splitids[s]))) for s in SPLITS}
    evaluations={};all_ranks={};all_metrics={};all_groups=[];dist=[];coverage=[];per_label=[];hybrid_details=[]
    for split in SPLITS:
      for rep in REPS:
        group_key=split+'/'+rep;p=out/split/rep;p.mkdir(parents=True)
        model_rows={};ranks={};lexical={r['profile_id']:r for r in rows(ranking_dir/split/rep/'profile_diagnostics.csv')}
        for model in MODELS:
            ranked=read_rankings(ranking_dir/split/rep/(model+'_full.npz'),splitids[split],candidate_map);ranks[model]=ranked
            if model!='tfidf' and not np.array_equal(ranked['candidates'],ranks['tfidf']['candidates']):raise ValueError('Model candidate arrays differ')
            values=[];frequency={3:Counter(),5:Counter()};observed=Counter();recovered={3:Counter(),5:Counter()}
            for i,pid in enumerate(splitids[split]):
                candidate_ids=ranked['candidates'][ranked['order'][i]].tolist();ref=positives[pid]
                metric=observed_metrics(candidate_ids,ref,ranked['candidates'].tolist());info=token_data[(split,rep,pid)];meta=metadata[pid]
                before=int(info['content_tokens']);discarded=int(info['discarded_content_tokens'])
                row={'profile_id':pid,'model':model,'split':split,'representation':rep,**metric,
                    'total_tokens_with_special':int(info['total_tokens_with_special']),'retained_content_tokens':int(info['retained_content_tokens']),
                    'truncation_fraction':discarded/before if before else 0.,'source_title_count':int(meta['source_title_count']),'selected_title_count':int(meta['selected_title_count']),
                    'zero_lexical_match':lexical[pid]['zero_lexical_match']}
                values.append(row);observed.update(ref)
                for k in (3,5):
                    frequency[k].update(candidate_ids[:k]);recovered[k].update(set(candidate_ids[:k]) & set(ref))
            model_rows[model]=values
            for k in (3,5):
                agg=aggregate(values,k)
                for hit in range(4):dist.append({'split':split,'representation':rep,'model':model,'k':k,'observed_hit_count':hit,'profiles':agg[f'profiles_with_{hit}_hits']})
                coverage.append({'split':split,'representation':rep,'model':model,'k':k,'unique_candidates_recommended':len(frequency[k]),'vocabulary_size':len(candidate_map),'percentage_vocabulary':100*len(frequency[k])/len(candidate_map),'total_recommendations':sum(frequency[k].values())})
                for cid in sorted(candidate_map):
                    per_label.append({'split':split,'representation':rep,'model':model,'k':k,'interest_id':cid,'source_label':candidate_map[cid],
                        'times_recommended':frequency[k][cid],'observed_positive_profiles':observed[cid],'recovered_observed_positives':recovered[k][cid],
                        'observed_recovery_fraction':recovered[k][cid]/observed[cid] if observed[cid] else '', 'adequate_observations_at_least_10':str(observed[cid]>=10).lower()})
        pairs=compare_hybrid(ranks['semantic'],ranks['hybrid'])
        if not all(x['top3_identical'] and x['top5_identical'] for x in pairs):raise ValueError('Semantic and hybrid top-five differ')
        for left,right in zip(model_rows['semantic'],model_rows['hybrid']):
            if any(left[m]!=right[m] for m in METRICS):raise ValueError('Identical top-five has non-identical metrics')
        hybrid_details.extend([{'split':split,'representation':rep,**r} for r in pairs])
        recovery,proxy=primary_tables(model_rows);comparison=compute_comparisons(model_rows,indices[split]);profile_rows=[r for m in MODELS for r in model_rows[m]]
        save_csv(p/'primary_recovery_metrics.csv',recovery);save_csv(p/'annotation_proxy_metrics.csv',proxy);save_csv(p/'per_profile_metrics.csv',profile_rows)
        save_csv(p/'paired_model_comparison.csv',comparison);save_csv(p/'bootstrap_intervals.csv',comparison)
        evaluations[group_key]=model_rows;all_ranks[group_key]=ranks;all_metrics[group_key]=recovery;all_metrics[group_key+'/proxy']=proxy
        print('Evaluated',group_key,'profiles',len(splitids[split]),flush=True)
        dimensions={'truncation':['none','moderate_0_to_0.33','heavy_above_0.33'],'token_length':['at_most_256','257_to_512','above_512'],
           'source_title_count':['at_most_10','11_to_30','31_to_60','above_60'],'selected_title_count':['at_most_10','11_to_20','21_to_30'],
           'retained_content_tokens':['under_5','at_least_5'],'tfidf_candidate_feature_match':['none','present']}
        for model in MODELS:
            for dimension,names in dimensions.items():
                for name in names:
                    subset=[r for r in model_rows[model] if subgroup(r,dimension)==name]
                    all_groups.append({'split':split,'representation':rep,'model':model,'dimension':dimension,'group':name,'profiles':len(subset),
                        'macro_recovery_at_3':sum(r['recovery_at_3'] for r in subset)/len(subset) if subset else '',
                        'macro_recovery_at_5':sum(r['recovery_at_5'] for r in subset)/len(subset) if subset else ''})
    masking=[]
    for split in SPLITS:
      for model in MODELS:
        left=evaluations[split+'/original_titles'][model];right=evaluations[split+'/masked'][model]
        if [x['profile_id'] for x in left]!=[x['profile_id'] for x in right]:raise ValueError('Representation cohort mismatch')
        for metric in METRICS:
            diff=np.array([a[metric]-b[metric] for a,b in zip(left,right)]);lo,hi=paired_bootstrap(diff,indices[split]);masking.append({'split':split,'model':model,'metric':metric,'direction':'original_titles_minus_masked','profiles':len(diff),'mean_difference':float(diff.mean()),
                'original_higher':int((diff>0).sum()),'masked_higher':int((diff<0).sum()),'equal':int((diff==0).sum()),'bootstrap_resamples':2000,'ci_95_lower':lo,'ci_95_upper':hi})
    save_csv(out/'analysis/masking_sensitivity.csv',masking);save_csv(out/'analysis/truncation_analysis.csv',all_groups)
    save_csv(out/'analysis/recovered_positive_distribution.csv',dist);save_csv(out/'analysis/candidate_coverage.csv',coverage)
    save_csv(out/'analysis/per_label_frequency_and_recovery.csv',per_label);save_csv(out/'analysis/semantic_hybrid_full_rank_comparison.csv',hybrid_details)
    key='heldout/masked';by_model={m:{r['profile_id']:r for r in evaluations[key][m]} for m in MODELS};original={m:{r['profile_id']:r for r in evaluations['heldout/original_titles'][m]} for m in MODELS}
    conditions={'all_models_recover_at_least_one':lambda p:all(by_model[m][p]['hits_at_5']>0 for m in MODELS),
        'tfidf_hit_semantic_no_hit':lambda p:by_model['tfidf'][p]['hits_at_5']>0 and by_model['semantic'][p]['hits_at_5']==0,
        'semantic_hit_tfidf_no_hit':lambda p:by_model['semantic'][p]['hits_at_5']>0 and by_model['tfidf'][p]['hits_at_5']==0,
        'no_model_recovers':lambda p:all(by_model[m][p]['hits_at_5']==0 for m in MODELS),
        'representation_difference_at_least_one_hit':lambda p:any(abs(original[m][p]['hits_at_5']-by_model[m][p]['hits_at_5'])>=1 for m in MODELS),
        'heavy_masked_truncation':lambda p:by_model['tfidf'][p]['truncation_fraction']>.33}
    cases=[];rank_index={p:i for i,p in enumerate(splitids['heldout'])}
    for category,condition in conditions.items():
        eligible=[p for p in splitids['heldout'] if condition(p)]
        if not eligible:
            cases.append({'category':category,'eligible_profiles':0,'profile_id':'','observed_positive_labels_json':'','predictions_json':'','recovery_json':'','metadata_json':'','interpretation':ASSUMPTION});continue
        pid=eligible[0];i=rank_index[pid];observed_ids=set(positives[pid]);predictions={};recovery={}
        for rep in REPS:
          predictions[rep]={};recovery[rep]={}
          for model in MODELS:
            r=all_ranks['heldout/'+rep][model];top=r['candidates'][r['order'][i,:5]]
            predictions[rep][model]=[{'interest_id':cid,'source_label':candidate_map[cid],'source_observed_positive':cid in observed_ids} for cid in top]
            value=evaluations['heldout/'+rep][model][i];recovery[rep][model]={'recovery_at_3':value['recovery_at_3'],'recovery_at_5':value['recovery_at_5']}
        meta={rep:{k:evaluations['heldout/'+rep]['tfidf'][i][k] for k in ('total_tokens_with_special','retained_content_tokens','truncation_fraction','source_title_count','selected_title_count','zero_lexical_match')} for rep in REPS}
        dump=lambda value:json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))
        cases.append({'category':category,'eligible_profiles':len(eligible),'profile_id':pid,'observed_positive_labels_json':dump([{'interest_id':v,'source_label':candidate_map[v]} for v in positives[pid]]),
          'predictions_json':dump(predictions),'recovery_json':dump(recovery),'metadata_json':dump(meta),'interpretation':ASSUMPTION})
    save_csv(out/'analysis/selected_failure_cases.csv',cases)
    figure_report(out,all_metrics,masking,all_groups)
    report=['# Task 016 — observed-interest recovery','','Primary: held-out / masked. All results use the same 883 source name keys, 2,649 observed positives and 789 candidates. '+ASSUMPTION+' These are not thesis-suitability results.','','## Primary observed-interest recovery','','| Model | Recovery@3 | Recovery@5 | Hit rate@3 | Hit rate@5 |','|---|---:|---:|---:|---:|']
    names={'tfidf':'TF-IDF','semantic':'Sentence-BERT','hybrid':'Hybrid'}
    for r in all_metrics['heldout/masked']:report.append(f"| {names[r['model']]} | {r['recovery_at_3_macro']:.4f} | {r['recovery_at_5_macro']:.4f} | {r['hit_rate_at_3']:.4f} | {r['hit_rate_at_5']:.4f} |")
    report+=['','## Annotation-based proxy evaluation','','| Model | NDCG@3 | NDCG@5 | Precision@3 | Precision@5 | Recall@5 |','|---|---:|---:|---:|---:|---:|']
    for r in all_metrics['heldout/masked/proxy']:report.append(f"| {names[r['model']]} | {r['proxy_ndcg_at_3']:.4f} | {r['proxy_ndcg_at_5']:.4f} | {r['proxy_precision_at_3']:.4f} | {r['proxy_precision_at_5']:.4f} | {r['proxy_recall_at_5']:.4f} |")
    report+=['','Proxy Recall@K is numerically identical to observed-interest Recovery@K. Unannotated candidates are not verified negatives. Semantic and Hybrid have identical Top-5 lists and metrics here because independent skill and interest features are unavailable; clipping of negative semantic scores changes lower full-rank positions.','',
      'Paired comparisons and 2,000-resample key-level percentile intervals are in `paired_model_comparison.csv`; source name keys are not verified independent persons. Masking sensitivity and descriptive truncation subgroups are separate analyses, not causal effects. Original-title wording, masking and the 256-token prefix can jointly influence results. Task 014 title ordering is alphabetical, not temporal.','',
      'Real literature interests are incomplete, publication title equality is not publication identity, pretrained-model exposure is unknown, and the precise source release is unverified. No independent thesis-direction judgments were used. Cases were selected by predeclared pseudonymous-ID rules; unannotated recommendations are unjudged.']
    (out/'final_evaluation_report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    # Recheck every source after computation before publishing hashes.
    _,_,_,source_after=audit_sources(benchmark,ranking_dir)
    if source_after!=source:raise ValueError('Inputs changed during evaluation')
    manifest={'schema_version':'task016_v1','primary':'heldout/masked','assumption':ASSUMPTION,'source_hashes':source,
        'implementation_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in [ROOT/'scripts/run_task016_oag_evaluation.py',ROOT/'src/researchpath/evaluation/oag_partial_labels.py']},
        'output_sha256':{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}}
    save_json(out/'manifests/evaluation_manifest.json',manifest)
    print('Completed',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--benchmark-dir',type=Path,default=ROOT/'data/benchmarks/oag_interest_v1');p.add_argument('--rankings-dir',type=Path,default=ROOT/'outputs/task015_oag_models_v1');p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task016_oag_evaluation_v1');p.add_argument('--validate-only',action='store_true')
    run(p.parse_args())
if __name__=='__main__':main()
