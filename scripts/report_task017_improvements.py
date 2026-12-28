#!/usr/bin/env python3
"""Analyze frozen Task 017 rankings; no model inference or tuning."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from researchpath.benchmarks.oag_interest_inference import sha
from researchpath.evaluation.oag_partial_labels import paired_bootstrap
from run_task017_improvements import csvrows,write_csv,write_json,source_audit,code_hashes,read_split_references,score_rankings,metrics_summary

SPLITS=('validation','heldout'); REPS=('masked','original_titles');NEW=('popularity','tfidf_full','tfidf_matched','semantic_titles');OLD=('tfidf','semantic','hybrid')
METRICS=('recovery_at_3','recovery_at_5','proxy_ndcg_at_5','hit_rate_at_5')
COMPARISONS=(('tfidf_full','tfidf'),('tfidf_matched','tfidf'),('semantic_titles','semantic'),('semantic_titles','tfidf_matched'),('popularity','tfidf'),('popularity','semantic'),('tfidf_full','popularity'),('semantic_titles','popularity'))
LABELS={'popularity':'Popularity (train only)','tfidf':'Original TF-IDF (prefix)','tfidf_full':'TF-IDF full history','tfidf_matched':'TF-IDF matched 12 titles','semantic':'Original Sentence-BERT (prefix)','semantic_titles':'Sentence-BERT title mean','hybrid':'Original Hybrid (prefix)'}


def read_saved(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def read_metric_rows(path,method_column):
    grouped={}
    for row in csvrows(path):
        method=row[method_column];pid=row['profile_id'];grouped.setdefault(method,[]).append({'profile_id':pid,**{k:(int(v) if k in ('observed_positives','hits_at_3','hits_at_5','hit_rate_at_3','hit_rate_at_5') else float(v)) for k,v in row.items() if k in ('observed_positives','hits_at_3','hits_at_5','recovery_at_3','recovery_at_5','hit_rate_at_3','hit_rate_at_5','proxy_ndcg_at_3','proxy_ndcg_at_5','proxy_precision_at_3','proxy_precision_at_5','proxy_recall_at_3','proxy_recall_at_5')}})
    return grouped


def metric_equal(left,right):
    if [x['profile_id'] for x in left]!=[x['profile_id'] for x in right]:return False
    fields=('observed_positives','hits_at_3','hits_at_5','recovery_at_3','recovery_at_5','hit_rate_at_3','hit_rate_at_5','proxy_ndcg_at_3','proxy_ndcg_at_5','proxy_precision_at_3','proxy_precision_at_5','proxy_recall_at_3','proxy_recall_at_5')
    return all(abs(float(a[k])-float(b[k]))<1e-12 for a,b in zip(left,right) for k in fields)


def bootstrap_rows(left,right,bootstrap,experimental,baseline,split,rep):
    if [x['profile_id'] for x in left]!=[x['profile_id'] for x in right]:raise ValueError('Profile alignment mismatch')
    out=[]
    for metric in METRICS:
        diff=np.array([float(x[metric])-float(y[metric]) for x,y in zip(left,right)]);low,high=paired_bootstrap(diff,bootstrap)
        baseline_mean=float(np.mean([r[metric] for r in right]));experiment_mean=float(np.mean([r[metric] for r in left]))
        out.append({'split':split,'representation':rep,'experimental':experimental,'baseline':baseline,'metric':metric,'profiles':len(diff),
          'experiment_mean':experiment_mean,'baseline_mean':baseline_mean,'absolute_difference':float(diff.mean()),'percentage_point_difference':100*float(diff.mean()),
          'relative_change_percent':100*float(diff.mean())/baseline_mean if baseline_mean else '',
          'improved_profiles':int((diff>0).sum()),'worsened_profiles':int((diff<0).sum()),'tied_profiles':int((diff==0).sum()),
          'bootstrap_seed':16016,'bootstrap_resamples':len(bootstrap),'ci_95_lower':low,'ci_95_upper':high})
    return out


def rank_changes(experimental,baseline):
    if not np.array_equal(experimental['profile_ids'],baseline['profile_ids']) or not np.array_equal(experimental['candidate_ids'],baseline['candidate_ids']):raise ValueError('Ranking profile/candidate alignment differs')
    a=experimental['candidate_index'];b=baseline['candidate_index']
    return {'profiles':len(a),'top1_changed':int(np.sum(a[:,0]!=b[:,0])),'top5_order_changed':int(np.sum(np.any(a[:,:5]!=b[:,:5],axis=1))),
            'full_order_changed':int(np.sum(np.any(a!=b,axis=1)))}


def report(args):
    study=args.study_dir.resolve();dest=args.output_dir.resolve();allowed=(ROOT/'outputs').resolve()
    if dest==allowed or allowed not in dest.parents:raise ValueError('Output must be below outputs/')
    if (dest/'analysis').exists() or (dest/'figures').exists() or (dest/'final_improvement_report.md').exists():raise FileExistsError('Report output exists')
    b=args.benchmark_dir.resolve();rankroot=args.rankings_dir.resolve();ev=args.evaluation_dir.resolve();source=source_audit(b,rankroot,ev)
    frozen=json.loads((study/'protocol/frozen_config.json').read_text(encoding='utf-8'))
    if frozen['code_hashes']!=code_hashes() or frozen['source_hashes']!=source or frozen['experimental_config_sha256']!=sha(study/'protocol/experimental_config.json'):raise ValueError('Frozen code or source changed')
    for name,h in frozen['validation_output_sha256'].items():
        if sha(study/name)!=h:raise ValueError('Frozen validation changed')
    for folder in ('validation','heldout_exploratory'):
        stage=json.loads((study/folder/'stage_manifest.json').read_text(encoding='utf-8'))
        if stage['status']!='complete' or stage['source_hashes']!=source or stage['code_hashes']!=frozen['code_hashes']:raise ValueError('Invalid stage manifest')
        for name,h in stage['output_sha256'].items():
            if sha(study/name)!=h:raise ValueError('Stage output changed: '+name)
    dest.mkdir(parents=True,exist_ok=True);(dest/'analysis').mkdir();(dest/'figures').mkdir()
    assignments=csvrows(b/'split_assignments.csv');splitids={s:sorted(r['profile_id'] for r in assignments if r['split']==s) for s in SPLITS}
    all_rows={};summary=[];pairs=[];rankstats=[];runtime=[];exposure=[];masking=[]
    for split in SPLITS:
      folder='validation' if split=='validation' else 'heldout_exploratory';refs=read_split_references(b/'source_label_positives.csv',splitids[split]);bootstrap=np.random.default_rng(16016).integers(0,len(refs),size=(2000,len(refs)))
      stage_data=json.loads((study/folder/'stage_diagnostics.json').read_text(encoding='utf-8'))
      for rep in REPS:
        directory=study/folder/rep;newrows=read_metric_rows(directory/'per_profile_metrics.csv','method');oldrows=read_metric_rows(ev/split/rep/'per_profile_metrics.csv','model')
        for method in NEW:
            recalculated=score_rankings(directory/(method+'_full.npz'),refs)
            if not metric_equal(recalculated,newrows[method]):raise ValueError('Saved experimental metrics do not reproduce: '+method)
        for model in OLD:
            recalculated=score_rankings(rankroot/split/rep/(model+'_full.npz'),refs)
            if not metric_equal(recalculated,oldrows[model]):raise ValueError('Task016 historical metrics do not reproduce: '+model)
        values={**oldrows,**newrows};all_rows[(split,rep)]=values
        for method in (*OLD,*NEW):
            r=metrics_summary(method,values[method]);summary.append({'split':split,'representation':rep,'method_status':'historical_fixed' if method in OLD else 'exploratory_followup' if split=='heldout' else 'validation_experiment',**r})
        for exp,baseline in COMPARISONS:pairs.extend(bootstrap_rows(values[exp],values[baseline],bootstrap,exp,baseline,split,rep))
        for exp,baseline in [('tfidf_full','tfidf'),('tfidf_matched','tfidf'),('semantic_titles','semantic'),('semantic_titles','tfidf_matched'),('popularity','tfidf')]:
            a=read_saved(directory/(exp+'_full.npz'));basepath=directory/(baseline+'_full.npz') if baseline in NEW else rankroot/split/rep/(baseline+'_full.npz');bb=read_saved(basepath)
            rankstats.append({'split':split,'representation':rep,'experimental':exp,'baseline':baseline,**rank_changes(a,bb)})
        diag=stage_data['representations'][rep];runtime.append({'split':split,'representation':rep,'candidate_model_initialization_seconds':stage_data['model_initialization']['candidate_model_init_and_encoding_seconds'],
          'title_view_build_seconds':stage_data['title_view_build_seconds'],**diag,'timing_scope':'separate phases; not controlled equal-cost model benchmark'})
        t=csvrows(directory/'token_coverage.csv');coverage=csvrows(study/folder/'title_coverage.csv')
        if len(t)!=len(refs) or len(coverage)!=len(refs):raise ValueError('Coverage profile count mismatch')
        hist=csvrows(rankroot/'diagnostics/profile_token_lengths.csv');h=[r for r in hist if r['split']==split and r['representation']==rep]
        exposure.append({'split':split,'representation':rep,'profiles':len(t),'full_history_total_retained_titles':sum(int(r['retained_title_count']) for r in t),
          'full_history_mean_retained_titles':float(np.mean([int(r['retained_title_count']) for r in t])),'matched_total_selected_titles':sum(int(r['selected_title_count']) for r in t),
          'matched_mean_selected_titles':float(np.mean([int(r['selected_title_count']) for r in t])),'matched_title_limit':12,
          'full_history_mean_word_tokens':float(np.mean([int(r['full_word_tokens']) for r in t])),'full_history_mean_transformer_tokens':float(np.mean([int(r['full_transformer_tokens']) for r in t])),
          'historical_prefix_mean_retained_transformer_tokens':float(np.mean([int(r['retained_content_tokens']) for r in h])),
          'selected_individual_titles_over_256_tokens':sum(int(r['individual_titles_over_256_tokens']) for r in t),
          'tfidf_full_zero_lexical_profiles':sum(int(r['tfidf_full_matching_features'])==0 for r in t),'tfidf_matched_zero_lexical_profiles':sum(int(r['tfidf_matched_matching_features'])==0 for r in t)})
        print('Verified saved metrics',split,rep,flush=True)
    for split in SPLITS:
      bootstrap=np.random.default_rng(16016).integers(0,len(splitids[split]),size=(2000,len(splitids[split])))
      for method in NEW:
        masking.extend(bootstrap_rows(all_rows[(split,'original_titles')][method],all_rows[(split,'masked')][method],bootstrap,method+'_original_titles',method+'_masked',split,'paired_representation'))
    write_csv(dest/'analysis/recovery_comparison.csv',summary);write_csv(dest/'analysis/paired_differences.csv',pairs);write_csv(dest/'analysis/bootstrap_intervals.csv',pairs)
    write_csv(dest/'analysis/masking_sensitivity.csv',masking);write_csv(dest/'analysis/ranking_changes.csv',rankstats);write_csv(dest/'analysis/runtime_comparison.csv',runtime);write_csv(dest/'analysis/input_exposure.csv',exposure)
    cases=[];ref=all_rows[('heldout','masked')];lookup={m:{r['profile_id']:r for r in ref[m]} for m in ref};pids=splitids['heldout']
    for exp,base in [('tfidf_full','tfidf'),('semantic_titles','semantic'),('semantic_titles','tfidf_matched')]:
      for direction in ('improved','worsened'):
        eligible=[p for p in pids if (lookup[exp][p]['recovery_at_5']>lookup[base][p]['recovery_at_5'] if direction=='improved' else lookup[exp][p]['recovery_at_5']<lookup[base][p]['recovery_at_5'])]
        pid=eligible[0] if eligible else '';cases.append({'experimental':exp,'baseline':base,'direction':direction,'selection':'lexicographically first pseudonymous profile ID','eligible_profiles':len(eligible),
           'profile_id':pid,'baseline_recovery_at_5':lookup[base][pid]['recovery_at_5'] if pid else '', 'experimental_recovery_at_5':lookup[exp][pid]['recovery_at_5'] if pid else ''})
    write_csv(dest/'analysis/selected_cases.csv',cases)
    import importlib.metadata,platform
    write_json(dest/'analysis/software_versions.json',{'python':platform.python_version(),**{n:importlib.metadata.version(n) for n in ('numpy','pandas','matplotlib','scikit-learn')},'model_and_torch_versions':'see stage_diagnostics.json'})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chosen=['popularity','tfidf','tfidf_full','tfidf_matched','semantic','semantic_titles','hybrid'];subset=[next(r for r in summary if r['split']=='heldout' and r['representation']=='masked' and r['method']==m) for m in chosen]
    fig,ax=plt.subplots(figsize=(10,5));ax.bar(range(len(chosen)),[r['recovery_at_5'] for r in subset],color=['#777777','#4c78a8','#72b7b2','#54a24b','#f58518','#e45756','#b279a2']);ax.set_xticks(range(len(chosen)),[LABELS[x] for x in chosen],rotation=24,ha='right');ax.set_ylabel('Macro observed-interest Recovery@5');ax.set_ylim(0,1);ax.set_title('Previously examined held-out cohort: exploratory masked follow-up');fig.tight_layout();fig.savefig(dest/'figures/heldout_masked_recovery.png',dpi=180);plt.close(fig)
    repstats={m:[next(r for r in summary if r['split']=='heldout' and r['representation']==rep and r['method']==m)['recovery_at_5'] for rep in REPS] for m in NEW}
    fig,ax=plt.subplots(figsize=(9,5));x=np.arange(len(NEW));ax.bar(x-.18,[repstats[m][0] for m in NEW],.36,label='Masked');ax.bar(x+.18,[repstats[m][1] for m in NEW],.36,label='Original titles');ax.set_xticks(x,[LABELS[m] for m in NEW],rotation=20,ha='right');ax.set_ylim(0,1);ax.set_ylabel('Macro observed-interest Recovery@5');ax.set_title('Exploratory held-out: input sensitivity');ax.legend();fig.tight_layout();fig.savefig(dest/'figures/heldout_representation_sensitivity.png',dpi=180);plt.close(fig)
    table=[r for r in summary if r['split']=='heldout' and r['representation']=='masked'];report=['# Task 017 — controlled, exploratory follow-up','','Previously examined held-out researcher name keys are not an untouched independent test set. All results use 883 keys, 789 interest candidates, and three source-observed positives per key. Unannotated interests remain unjudged; zero gains are proxy arithmetic only. This is not a thesis-suitability evaluation.','','## Held-out masked numerical results','','| Method | Recovery@3 | Recovery@5 | NDCG@3 proxy | NDCG@5 proxy | Precision@3 proxy | Precision@5 proxy | Recall@5 proxy |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in chosen:
        r=next(x for x in table if x['method']==m);report.append(f"| {LABELS[m]} | {r['recovery_at_3']:.4f} | {r['recovery_at_5']:.4f} | {r['proxy_ndcg_at_3']:.4f} | {r['proxy_ndcg_at_5']:.4f} | {r['proxy_precision_at_3']:.4f} | {r['proxy_precision_at_5']:.4f} | {r['proxy_recall_at_5']:.4f} |")
    report+=['','## Paired exploratory contrasts','','Experimental minus baseline; paired percentile intervals resample name keys 2,000 times. Keys are not verified unique people.','','| Experimental | Baseline | Recovery@5 difference | 95% interval | Improved / worsened / tied |','|---|---|---:|---|---|']
    for r in pairs:
        if r['split']=='heldout' and r['representation']=='masked' and r['metric']=='recovery_at_5':report.append(f"| {LABELS[r['experimental']]} | {LABELS[r['baseline']]} | {r['absolute_difference']:.4f} | [{r['ci_95_lower']:.4f}, {r['ci_95_upper']:.4f}] | {r['improved_profiles']} / {r['worsened_profiles']} / {r['tied_profiles']} |")
    report+=['','The training-only popularity baseline is non-personalized. Full-history TF-IDF sees all titles surviving Task 014 exclusions; its comparison with the historical prefix changes the available information. Matched TF-IDF and title-level Sentence-BERT use the same hash-selected source title positions, but tokenization and pooling still differ. Hybrid has no independent skill or interest signals in this benchmark, so no independent hybrid improvement is claimed.','',
      'Input exposure, token counts, cache behavior, timing scopes, validation and original-title sensitivity results are in `analysis/`. Strict masking removes vocabulary terms; no unannotated candidate is a verified negative. Name-key ambiguity, title-level identity uncertainty, alphabetical historical ordering, tokenizer limits, unknown pretrained exposure and source-release provenance remain. Publication-title overlaps were controlled only under normalized string rules. Bootstrap intervals are descriptive and do not establish generalization or causality.','',
      'The numerical study supports reporting a qualified research-interest retrieval comparison; whether it is sufficient for final academic submission depends on supervisor and programme requirements. Completing the project still requires the requested final documentation, a demonstration that distinguishes research interests from thesis directions, and license/Git hygiene review. Claims about thesis-direction quality require independent human judgments.']
    (dest/'final_improvement_report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    manifest={'schema_version':'task017_report_v1','source_hashes':source,'frozen_config_sha256':sha(study/'protocol/frozen_config.json'),
      'validation_stage_manifest_sha256':sha(study/'validation/stage_manifest.json'),'heldout_stage_manifest_sha256':sha(study/'heldout_exploratory/stage_manifest.json'),
      'report_code_sha256':sha(Path(__file__)),'outputs_sha256':{p.relative_to(dest).as_posix():sha(p) for root in (dest/'analysis',dest/'figures') for p in sorted(root.rglob('*')) if p.is_file()}}
    manifest['outputs_sha256']['final_improvement_report.md']=sha(dest/'final_improvement_report.md');write_json(dest/'analysis/report_manifest.json',manifest)
    print('Completed report at',dest,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study-dir',type=Path,default=ROOT/'outputs/task017_improvement_v1');p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task017_improvement_v1');p.add_argument('--benchmark-dir',type=Path,default=ROOT/'data/benchmarks/oag_interest_v1');p.add_argument('--rankings-dir',type=Path,default=ROOT/'outputs/task015_oag_models_v1');p.add_argument('--evaluation-dir',type=Path,default=ROOT/'outputs/task016_oag_evaluation_v1');report(p.parse_args())
if __name__=='__main__':main()
