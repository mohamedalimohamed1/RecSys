#!/usr/bin/env python3
"""Create complete OAG interest rankings without reading relevance annotations."""
import argparse
import datetime
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from researchpath.data import profile_text
from researchpath.benchmarks.oag_interest_inference import (INPUTS,sha,load_inference_inputs,budget_text,rank_matrices,verify_existing_rankers,verify_ranking,write_json,write_csv)
from researchpath.recommendation.models.tfidf import TFIDFRanker
from researchpath.recommendation.models.hybrid import HybridRanker

MODEL='sentence-transformers/all-MiniLM-L6-v2'
REVISION='c9745ed1d9f207416be6d2e6f8de32d1f16199bf'
BATCH=16


def run(args):
    import os
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch,sentence_transformers,sklearn,transformers
    from huggingface_hub import snapshot_download
    out=args.output_dir.resolve(); base=(ROOT/'outputs').resolve()
    if out==base or base not in out.parents: raise ValueError('Output must be a new directory under outputs/')
    if out.exists(): raise FileExistsError('Output exists; choose a new directory')
    # Load only inference input files; the positive-reference file is never opened.
    p,c,manifest=load_inference_inputs(args.benchmark_dir,'validation','masked')
    manifest_hash=sha(args.benchmark_dir/'manifest.json');candidate_hash=sha(args.benchmark_dir/'candidate_interests.csv')
    source_inputs={name:sha(args.benchmark_dir/name) for name in INPUTS}
    torch.set_num_threads(1)
    snapshot=Path(snapshot_download(MODEL,revision=REVISION,local_files_only=True))
    if snapshot.name!=REVISION: raise ValueError('Unexpected model revision')
    started=time.perf_counter();tfidf=TFIDFRanker(c);hybrid=HybridRanker(c,model_name=str(snapshot));init=time.perf_counter()-started
    encoder=hybrid.model
    if str(encoder.device)!='cpu' or list(hybrid.weights)!=[.65,.25,.10]: raise ValueError('Unexpected model device or weights')
    max_len=encoder.max_seq_length
    if max_len!=256: raise ValueError('Tokenizer limit changed; review policy before inference')
    candidate_ids=np.array(c.direction_id.tolist(),dtype=str); candidate_labels=np.array(c.title.tolist(),dtype=str)
    out.mkdir(parents=True);(out/'manifests').mkdir();(out/'diagnostics').mkdir()
    config={'dataset_manifest_sha256':manifest_hash,'vocabulary_sha256':candidate_hash,'model_identifier':MODEL,'model_revision':REVISION,'device':str(encoder.device),
        'sentence_transformers_version':sentence_transformers.__version__,'transformers_version':transformers.__version__,'torch_version':torch.__version__,
        'scikit_learn_version':sklearn.__version__,'python_version':platform.python_version(),'embedding_dimension':encoder.get_sentence_embedding_dimension(),
        'normalization':True,'candidate_embeddings':'computed once by existing HybridRanker initialization and reused across all runs',
        'tfidf':{'fit':'candidate texts only','stop_words':'english','ngram_range':[1,2]},'hybrid_weights':hybrid.weights,'missing_components':'skills and independent interests unavailable; numeric zero, no weight redistribution',
        'tokenizer':MODEL+'@'+REVISION,'max_sequence_length':max_len,'special_tokens':encoder.tokenizer.num_special_tokens_to_add(pair=False),
        'text_budget':'deterministic token-offset prefix; same derived text for all three models per representation','batch_size':BATCH,'top_k':[3,5],
        'tie_break':'score descending; interest ID ascending','full_ranking_format':'NPZ: profile_ids, candidate_ids, candidate_index[profile,rank], scores[profile,rank]; hybrid also semantic_component',
        'float_comparison_atol':1e-7,'reference_annotations':'never read by inference', 'policy_sha256':sha(ROOT/'docs/task015_integration_policy.md')}
    write_json(out/'manifests/model_configuration.json',config)
    write_json(out/'manifests/dataset_manifest.json',{'task014_manifest_sha256':manifest_hash,'candidate_sha256':candidate_hash,'input_sha256':source_inputs,'split_counts':manifest['split_counts']})
    all_token=[];summary={};timings={};integrity={};subset_checks=[]
    for split in ('validation','heldout'):
      for representation in ('masked','original_titles'):
        key=split+'/'+representation
        profiles,candidates,again=load_inference_inputs(args.benchmark_dir,split,representation)
        if list(candidates.direction_id)!=list(candidate_ids) or sha(args.benchmark_dir/'manifest.json')!=manifest_hash: raise ValueError('Inputs changed during run')
        if args.smoke_profiles: profiles=profiles.iloc[:args.smoke_profiles].copy()
        start=time.perf_counter();texts=[]
        for _,row in profiles.iterrows():
            text,stats=budget_text(profile_text(row),encoder.tokenizer,max_len);texts.append(text)
            all_token.append({'split':split,'representation':representation,'profile_id':row.profile_id,**stats})
        token_elapsed=time.perf_counter()-start
        run_dir=out/split/representation;run_dir.mkdir(parents=True)
        from researchpath.benchmarks.oag_interest_inference import write_budget_profiles
        write_budget_profiles(run_dir/'profiles_budgeted.csv.gz',profiles,texts)
        n=len(profiles); width=len(candidate_ids)
        orders={m:np.empty((n,width),dtype=np.uint16) for m in ('tfidf','semantic','hybrid')}
        values={m:np.empty((n,width),dtype=np.float64) for m in orders};hybrid_components=np.empty((n,width),dtype=np.float64)
        records=[];times={'tokenization_seconds':token_elapsed,'profile_encoding_seconds':0.,'ranking_seconds':0.,'serialization_seconds':0.};compare={'tfidf_semantic':[], 'tfidf_hybrid':[], 'semantic_hybrid':[]}
        start_total=time.perf_counter()
        for start in range(0,n,BATCH):
            end=min(start+BATCH,n);batch_text=texts[start:end];batch=profiles.iloc[start:end]
            t=time.perf_counter();queries=np.asarray(encoder.encode(batch_text,batch_size=BATCH,normalize_embeddings=True,show_progress_bar=False));times['profile_encoding_seconds']+=time.perf_counter()-t
            t=time.perf_counter();mats,clipped=rank_matrices(tfidf,hybrid,batch_text,queries)
            if start==0:
                sample=batch.iloc[0].copy();sample['background']=batch_text[0]
                verify_existing_rankers(tfidf,hybrid,sample,queries[0],mats)
                # Real repeated encoding for exactly the same bounded first batch.
                repeat=np.asarray(encoder.encode(batch_text,batch_size=BATCH,normalize_embeddings=True,show_progress_bar=False))
                repeated,_=rank_matrices(tfidf,hybrid,batch_text,repeat)
                for model in orders:
                    if not np.array_equal(mats[model][0],repeated[model][0]) or not np.allclose(mats[model][1],repeated[model][1],atol=1e-7,rtol=0): raise ValueError('Repeat rankings or scores differ: '+model)
                subset_checks.append({'partition':key,'profiles':len(batch_text),'identical_ranking_ids':True,'score_atol':1e-7,'max_embedding_absolute_difference':float(np.max(np.abs(queries-repeat)))})
            for model in orders:
                order,matrix=mats[model];orders[model][start:end]=order;values[model][start:end]=np.take_along_axis(matrix,order,axis=1)
            hybrid_components[start:end]=np.take_along_axis(clipped,orders['hybrid'][start:end],axis=1)
            for j,(_,row) in enumerate(batch.iterrows()):
                ranking={model:orders[model][start+j] for model in orders}
                for name,a,b in [('tfidf_semantic','tfidf','semantic'),('tfidf_hybrid','tfidf','hybrid'),('semantic_hybrid','semantic','hybrid')]:
                    x,y=ranking[a],ranking[b];compare[name].append({'top1':int(x[0]==y[0]),'top3':len(set(x[:3])&set(y[:3])),'top5':len(set(x[:5])&set(y[:5])),'full':int(np.array_equal(x,y))})
                lexical=mats['tfidf'][1][j];z=int(np.count_nonzero(lexical==0))
                records.append({'profile_id':row.profile_id,'lexical_feature_matches':int(tfidf.vectorizer.transform([batch_text[j]]).nnz),'zero_score_candidates':z,'zero_lexical_match':str(z==width).lower(),
                    'tfidf_any_score_tie':str(len(np.unique(lexical))<width).lower(),'tfidf_top5_boundary_tie':str(values['tfidf'][start+j,4]==values['tfidf'][start+j,5]).lower(),
                    'semantic_negative_candidates':int(np.sum(mats['semantic'][1][j]<0)), 'semantic_hybrid_identical_full_ranking':str(np.array_equal(ranking['semantic'],ranking['hybrid'])).lower(),
                    'skill_status':'profile_unavailable','interest_status':'profile_unavailable'})
            times['ranking_seconds']+=time.perf_counter()-t
        for model in orders:
            verify_ranking(orders[model],values[model],width)
            if model=='hybrid' and not np.allclose(values[model],.65*hybrid_components,rtol=0,atol=1e-12): raise ValueError('Hybrid contributions do not reproduce score')
        t=time.perf_counter();profile_ids=np.array(profiles.profile_id.tolist(),dtype=str)
        for model in orders:
            extra={'semantic_component':hybrid_components} if model=='hybrid' else {}
            np.savez_compressed(run_dir/(model+'_full.npz'),profile_ids=profile_ids,candidate_ids=candidate_ids,candidate_index=orders[model],scores=values[model],**extra)
            for k in (3,5):
                rows=[]
                for i,pid in enumerate(profile_ids):
                    for j in range(k):
                        ix=int(orders[model][i,j]);r={'profile_id':pid,'rank':j+1,'interest_id':candidate_ids[ix],'source_label':candidate_labels[ix],'score':repr(float(values[model][i,j]))}
                        if model=='hybrid':r.update(semantic_component=repr(float(hybrid_components[i,j])),skill_component=0,interest_component=0,skill_status='profile_unavailable',interest_status='profile_unavailable')
                        rows.append(r)
                fields=list(rows[0]);write_csv(run_dir/(model+'_top'+str(k)+'.csv'),rows,fields)
        write_csv(run_dir/'profile_diagnostics.csv',records,list(records[0]));times['serialization_seconds']=time.perf_counter()-t;times['total_seconds']=time.perf_counter()-start_total
        comparisons={name:{'top1_agree':sum(r['top1'] for r in rows),'top3_overlap_mean':sum(r['top3'] for r in rows)/n,'top5_overlap_mean':sum(r['top5'] for r in rows)/n,'identical_full_rankings':sum(r['full'] for r in rows)} for name,rows in compare.items()}
        summary[key]={'profiles_processed':n,'candidates_per_profile':width,'execution_failures':0,'zero_lexical_match_profiles':sum(r['zero_lexical_match']=='true' for r in records),
            'zero_tfidf_score_rows':sum(r['zero_score_candidates'] for r in records),'tfidf_profiles_with_any_ties':sum(r['tfidf_any_score_tie']=='true' for r in records),
            'tfidf_profiles_with_top5_boundary_tie':sum(r['tfidf_top5_boundary_tie']=='true' for r in records),'negative_semantic_candidate_scores':sum(r['semantic_negative_candidates'] for r in records),
            'pairwise':comparisons}
        integrity[key]={'profiles':n,'candidate_count':width,'full_ranking_rows_per_model':n*width,'unique_candidates_per_profile':True,'finite_descending_tie_order':True,'top3_top5_are_prefixes':True,'hybrid_contributions_match':True}
        timings[key]=times
        print('Finished',key,summary[key],flush=True)
    write_csv(out/'diagnostics/profile_token_lengths.csv',all_token,list(all_token[0]))
    truncation={}
    for key in summary:
        s,r=key.split('/'); rows=[x for x in all_token if x['split']==s and x['representation']==r]; lengths=np.array([x['total_tokens_with_special'] for x in rows]);total=sum(x['content_tokens'] for x in rows);discard=sum(x['discarded_content_tokens'] for x in rows)
        truncation[key]={'profiles':len(rows),'within_limit':sum(not x['truncated'] for x in rows),'exceeding_limit':sum(x['truncated'] for x in rows),
            'token_length_min':int(lengths.min()),'token_length_median':float(np.median(lengths)),'token_length_p90':float(np.percentile(lengths,90)),'token_length_max':int(lengths.max()),
            'content_tokens_discarded':discard,'content_tokens_total':total,'fraction_tokens_discarded':discard/total if total else 0,'empty_profiles':0,'nearly_empty_under_five_content_tokens':sum(x['retained_content_tokens']<5 for x in rows)}
    write_json(out/'diagnostics/truncation_summary.json',truncation);write_json(out/'diagnostics/execution_summary.json',summary)
    write_json(out/'diagnostics/ranking_integrity.json',integrity);write_json(out/'diagnostics/runtime_summary.json',{'model_initialization_seconds':init,'runs':timings})
    write_json(out/'diagnostics/repeatability.json',subset_checks)
    (out/'task015_integration_report.md').write_text('# Task 015 integration\n\nThis is research-interest retrieval from OAG publication titles, not thesis suitability and not a relevance evaluation. Three existing models use the same token-budgeted inputs and 789 candidates for each split and representation. Source interest annotations were not read. See diagnostics and manifests for counts, truncation, component availability, agreement, exact file hashes and runtime. Full rankings use arrays documented in model_configuration.json; compact Top-3 and Top-5 files are CSV. Positive annotations remain separate in Task 014 for a future partial-label protocol. Semantic similarity does not establish expertise or relevance. Hybrid unavailable components remain zero; negative semantic scores are clipped, so ties can change its order. Masking can remove useful signal; name keys and the source release remain unverified.\n',encoding='utf-8')
    outputs={x.relative_to(out).as_posix():sha(x) for x in sorted(out.rglob('*')) if x.is_file()}
    write_json(out/'manifests/experiment_manifest.json',{'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'configuration_sha256':sha(out/'manifests/model_configuration.json'),
        'dataset_manifest_sha256':manifest_hash,'outputs_sha256':outputs,'status':'smoke_only' if args.smoke_profiles else 'complete','reference_labels_used':False})
    print('Completed',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--benchmark-dir',type=Path,default=ROOT/'data/benchmarks/oag_interest_v1');p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task015_oag_models_v1');p.add_argument('--smoke-profiles',type=int,default=0,help='Optional bounded smoke only; creates a separate incomplete run')
    args=p.parse_args()
    if args.smoke_profiles<0: p.error('smoke count must be nonnegative')
    run(args)

if __name__=='__main__': main()
