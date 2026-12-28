#!/usr/bin/env python3
"""Run bounded, frozen Task 017 representation comparisons without label injection."""
import argparse,csv,gzip,hashlib,io,json,platform,re,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from researchpath.benchmarks.oag_interest import mask,mask_pattern
from researchpath.benchmarks.oag_interest_inference import sha,verify_ranking
from researchpath.benchmarks.oag_title_representations import surviving_titles,title_views,training_popularity,normalized_mean,score_order
from researchpath.benchmarks.oag_interest_loader import load_interest_model_views
from researchpath.recommendation.models.tfidf import TFIDFRanker
from researchpath.recommendation.models.semantic import SemanticRanker
from researchpath.evaluation.oag_partial_labels import observed_metrics,aggregate,paired_bootstrap

MODEL='sentence-transformers/all-MiniLM-L6-v2';REVISION='c9745ed1d9f207416be6d2e6f8de32d1f16199bf';SEED=17017;LIMIT=12;BATCH=32
METHODS=('popularity','tfidf_full','tfidf_matched','semantic_titles')


def csvrows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write_csv(path,rows,fields=None):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def write_json(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')

def gzip_csv(path,rows,fields):
    with Path(path).open('wb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',filename='',mtime=0) as g:
            with io.TextIOWrapper(g,encoding='utf-8',newline='') as h:
                w=csv.DictWriter(h,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)


def source_audit(b,ranking,evaluation):
    bm=json.loads((b/'manifest.json').read_text(encoding='utf-8'));rm=json.loads((ranking/'manifests/experiment_manifest.json').read_text(encoding='utf-8'));em=json.loads((evaluation/'manifests/evaluation_manifest.json').read_text(encoding='utf-8'))
    if sha(b/'manifest.json')!=rm['dataset_manifest_sha256'] or sha(b/'manifest.json')!=em['source_hashes']['benchmark_manifest_sha256'] or sha(ranking/'manifests/experiment_manifest.json')!=em['source_hashes']['ranking_manifest_sha256']:raise ValueError('Prior manifest lineage mismatch')
    for n,h in bm['output_sha256'].items():
        if sha(b/n)!=h:raise ValueError('Benchmark changed: '+n)
    for n,h in rm['outputs_sha256'].items():
        if sha(ranking/n)!=h:raise ValueError('Task 015 changed: '+n)
    for n,h in em['output_sha256'].items():
        if sha(evaluation/n)!=h:raise ValueError('Task 016 changed: '+n)
    frozen=ROOT/'data/final/dataset_v1';fm=json.loads((frozen/'dataset_manifest.json').read_text(encoding='utf-8'))
    if sha(frozen/'dataset_manifest.json')!='e3b5a819d1ea0412b7f04965902e79d2310a20553471018906a496a65a3c2570' or any(sha(frozen/n)!=h for n,h in fm['output_hashes_sha256'].items()):raise ValueError('Frozen dataset changed')
    return {'benchmark_manifest_sha256':sha(b/'manifest.json'),'ranking_manifest_sha256':sha(ranking/'manifests/experiment_manifest.json'),
       'evaluation_manifest_sha256':sha(evaluation/'manifests/evaluation_manifest.json'),'titles_sha256':sha(b/'publication_titles.csv'),
       'candidates_sha256':sha(b/'candidate_interests.csv'),'splits_sha256':sha(b/'split_assignments.csv'),'references_sha256':sha(b/'source_label_positives.csv')}


def code_hashes():
    names=['scripts/run_task017_improvements.py','src/researchpath/benchmarks/oag_title_representations.py','src/researchpath/evaluation/oag_partial_labels.py','docs/task017_experimental_protocol.md']
    return {name:sha(ROOT/name) for name in names}


def read_split_references(path,allowed):
    allowed=set(allowed);result={x:[] for x in allowed}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            pid=row['profile_id']
            if pid not in allowed:continue
            if row['annotation_status']!='source_observed' or row['other_labels_status']!='unjudged':raise ValueError('Invalid source reference')
            result[pid].append(row['interest_id'])
    if any(len(x)!=3 or len(set(x))!=3 for x in result.values()):raise ValueError('Invalid split reference coverage')
    return result


def write_rank(path,profile_ids,candidate_ids,order,matrix):
    scores=np.take_along_axis(matrix,order,axis=1);verify_ranking(order,scores,len(candidate_ids))
    np.savez_compressed(path,profile_ids=np.asarray(profile_ids,dtype=str),candidate_ids=np.asarray(candidate_ids,dtype=str),candidate_index=order,scores=scores)


def score_rankings(path,refs):
    with np.load(path,allow_pickle=False) as z:
        profiles=z['profile_ids'];candidates=z['candidate_ids'];order=z['candidate_index'];scores=z['scores'];verify_ranking(order,scores,len(candidates))
        if set(profiles)!=set(refs):raise ValueError('Rank/reference profile mismatch')
        records=[]
        for i,pid in enumerate(profiles):records.append({'profile_id':str(pid),**observed_metrics(candidates[order[i]].tolist(),refs[str(pid)],candidates.tolist())})
    return records


def metrics_summary(method,records):
    a=aggregate(records,3);b=aggregate(records,5)
    return {'method':method,'profiles':len(records),'observed_positives':a['observed_positives'],'recovery_at_3':a['macro_recovery'],'recovery_at_5':b['macro_recovery'],
      'micro_recovery_at_3':a['micro_recovery'],'micro_recovery_at_5':b['micro_recovery'],'hit_rate_at_3':a['hit_rate'],'hit_rate_at_5':b['hit_rate'],
      **{k:float(np.mean([r[k] for r in records])) for k in ('proxy_ndcg_at_3','proxy_ndcg_at_5','proxy_precision_at_3','proxy_precision_at_5','proxy_recall_at_3','proxy_recall_at_5')}}


def prepare_encoder(candidates):
    import os
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch,sentence_transformers
    from huggingface_hub import snapshot_download
    torch.set_num_threads(1);snapshot=Path(snapshot_download(MODEL,revision=REVISION,local_files_only=True))
    if snapshot.name!=REVISION:raise ValueError('Pinned model revision not found')
    t=time.perf_counter();ranker=SemanticRanker(candidates,model_name=str(snapshot))
    if str(ranker.model.device)!='cpu' or ranker.model.max_seq_length!=256:raise ValueError('Unexpected model device or tokenizer limit')
    return ranker,{'candidate_model_init_and_encoding_seconds':time.perf_counter()-t,'model':MODEL,'revision':REVISION,'device':str(ranker.model.device),'embedding_dimension':ranker.model.get_sentence_embedding_dimension(),'torch_version':torch.__version__,'sentence_transformers_version':sentence_transformers.__version__}


def prepare_popularity(b,assignments,candidate_ids):
    train={r['profile_id'] for r in assignments if r['split']=='train'}
    def training_refs():
        with (b/'source_label_positives.csv').open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                if row['profile_id'] in train:yield row
    order,counts=training_popularity(assignments,training_refs(),candidate_ids)
    return order,counts


def compare_historical_baseline(b,split,views):
    # Task 014 selected the first 30 retained titles under its character budget.
    from researchpath.benchmarks.oag_interest_loader import load_interest_model_views
    pattern=mask_pattern([x['source_label'] for x in csvrows(b/'candidate_interests.csv')])
    for rep in ('masked','original_titles'):
        profiles,_=load_interest_model_views(b,rep,split)
        for _,row in profiles.iterrows():
            if row.profile_id not in views:continue
            chosen=[];n=0
            for text in views[row.profile_id]['full']['original_titles']:
                cost=len(text)+(3 if chosen else 0)
                if len(chosen)>=30 or n+cost>10000:break
                chosen.append(text);n+=cost
            original=' | '.join(chosen)
            expected=mask(original,pattern)[0] if rep=='masked' else original
            if expected!=row.background:raise ValueError('Retained source titles do not reproduce Task 014: '+row.profile_id)


def encode_cached(encoder,texts,cache,diagnostics):
    missing=sorted(set(texts)-cache.keys()); diagnostics['requested_title_occurrences']+=len(texts);diagnostics['unique_cache_misses']+=len(missing);diagnostics['cache_reused_occurrences']+=len(texts)-len(missing)
    if missing:
        start=time.perf_counter();emb=np.asarray(encoder.encode(missing,batch_size=BATCH,normalize_embeddings=True,show_progress_bar=False));diagnostics['title_encoding_seconds']+=time.perf_counter()-start
        if emb.ndim!=2 or emb.shape[0]!=len(missing) or not np.isfinite(emb).all() or not np.allclose(np.linalg.norm(emb,axis=1),1,atol=1e-5):raise ValueError('Invalid title embeddings')
        cache.update(zip(missing,emb))
    return [cache[t] for t in texts]


def execute_stage(args,split):
    b=args.benchmark_dir.resolve();rankroot=args.rankings_dir.resolve();evaluation=args.evaluation_dir.resolve();out=args.output_dir.resolve();allowed=(ROOT/'outputs').resolve()
    if out==allowed or allowed not in out.parents:raise ValueError('Output must be under outputs')
    provenance=source_audit(b,rankroot,evaluation)
    if split=='validation':
        if out.exists():raise FileExistsError('Output exists; choose unused output')
        out.mkdir(parents=True);(out/'protocol').mkdir();(out/'baselines').mkdir()
        config={'seed':SEED,'selected_title_limit':LIMIT,'tfidf_full':'all Task014 retained title rows after exclusions',
          'matched_selection':'SHA256(seed NUL normalized title), then title and source position; same selected titles for both representations',
          'selection':'no labels','pooling':'L2 normalized mean of normalized title embeddings','masking':'unchanged Task014 fixed vocabulary',
          'candidate_source':'Task014 authentic interest IDs','model':MODEL,'revision':REVISION,'device':'cpu','threads':1,'batch_size':BATCH,
          'primary':'masked','heldout':'exploratory; previously examined','bootstrap_seed':16016,'bootstrap_resamples':2000,'smoke_profiles':args.smoke_profiles,
          'protocol_sha256':sha(ROOT/'docs/task017_experimental_protocol.md'),'source_hashes':provenance}
        write_json(out/'protocol/experimental_config.json',config)
        (out/'protocol/experimental_design.md').write_text((ROOT/'docs/task017_experimental_protocol.md').read_text(encoding='utf-8-sig'),encoding='utf-8')
    else:
        if args.smoke_profiles:raise ValueError('Held-out smoke is not a full experiment')
        frozen=out/'protocol/frozen_config.json'
        if not frozen.is_file():raise ValueError('Validation and frozen configuration required before held-out')
        info=json.loads(frozen.read_text(encoding='utf-8'));config=json.loads((out/'protocol/experimental_config.json').read_text(encoding='utf-8'))
        if config['smoke_profiles'] or info['experimental_config_sha256']!=sha(out/'protocol/experimental_config.json') or info['validation_stage_manifest_sha256']!=sha(out/'validation/stage_manifest.json') or info['source_hashes']!=provenance or info['code_hashes']!=code_hashes():raise ValueError('Frozen configuration, code, or sources changed')
        for name,h in info['validation_output_sha256'].items():
            if sha(out/name)!=h:raise ValueError('Validation results changed after freeze')
    target=out/('validation' if split=='validation' else 'heldout_exploratory')
    if target.exists():raise FileExistsError('Stage output exists; preserve it')
    assignments=csvrows(b/'split_assignments.csv');profiles,candidates=load_interest_model_views(b,'masked',split)
    profiles=profiles.sort_values('profile_id',kind='stable').reset_index(drop=True);candidates=candidates.sort_values('direction_id',kind='stable').reset_index(drop=True)
    if args.smoke_profiles:profiles=profiles.iloc[:args.smoke_profiles].copy()
    pids=profiles.profile_id.tolist();ids=candidates.direction_id.tolist();vocab=candidates.title.tolist()
    if len(set(pids))!=len(pids) or len(ids)!=789 or len(set(ids))!=789:raise ValueError('Invalid profile/candidate universe')
    if not args.smoke_profiles and len(pids)!={'validation':885,'heldout':883}[split]:raise ValueError('Wrong split size')
    title_start=time.perf_counter();entries=surviving_titles(b/'publication_titles.csv',pids);views,coverage=title_views(entries,vocab,LIMIT,SEED);title_seconds=time.perf_counter()-title_start
    compare_historical_baseline(b,split,views)
    popularity,counts=prepare_popularity(b,assignments,ids)
    if split=='validation':write_csv(out/'baselines/training_label_frequency.csv',[{'interest_id':cid,'training_observed_frequency':counts[cid]} for cid in sorted(ids)],['interest_id','training_observed_frequency'])
    else:
        saved=csvrows(out/'baselines/training_label_frequency.csv')
        if {r['interest_id']:int(r['training_observed_frequency']) for r in saved}!={cid:counts[cid] for cid in ids}:raise ValueError('Training popularity changed after freeze')
    tfidf=TFIDFRanker(candidates);semantic,model_info=prepare_encoder(candidates);encoder=semantic.model
    if list(semantic.directions.direction_id)!=ids or list(tfidf.directions.direction_id)!=ids:raise ValueError('Candidate order mismatch')
    candidate_matrix=np.asarray(semantic.embeddings,dtype=np.float64)
    if not np.allclose(np.linalg.norm(candidate_matrix,axis=1),1,atol=1e-5):raise ValueError('Candidate embeddings not normalized')
    target.mkdir(parents=True)
    selected=[]
    for pid in pids:
        for pos,item in enumerate(views[pid]['selected'],1):selected.append({'profile_id':pid,'selection_rank':pos,'source_title_position':item['position'],'original_title_sha256':hashlib.sha256(item['title'].encode('utf-8')).hexdigest(),
          'masked_title_sha256':hashlib.sha256(item['masked'].encode('utf-8')).hexdigest()})
    gzip_csv(target/'selected_title_provenance.csv.gz',selected,['profile_id','selection_rank','source_title_position','original_title_sha256','masked_title_sha256'])
    write_csv(target/'title_coverage.csv',coverage)
    for rep in ('masked','original_titles'):(target/rep).mkdir()
    cache={};run_diagnostics={};cache_total={'requested_title_occurrences':0,'unique_cache_misses':0,'cache_reused_occurrences':0,'title_encoding_seconds':0.0}
    pos={cid:i for i,cid in enumerate(ids)};pop_vector=np.array([counts[cid] for cid in ids],dtype=float)
    if [ids[i] for i in score_order(pop_vector[None,:])[0]]!=popularity:raise ValueError('Popularity ranking order mismatch')
    all_rows={}
    for rep in ('masked','original_titles'):
        folder=target/rep;t=time.perf_counter();full=[' | '.join(views[p]['full'][rep]) for p in pids];matched=[' | '.join(x[rep] for x in views[p]['selected']) for p in pids]
        if any(not re.search(r'\w',x) for x in full+matched):raise ValueError('Unusable text not allowed')
        t0=time.perf_counter();full_x=tfidf.vectorizer.transform(full);full_scores=cosine_similarity(full_x,tfidf.matrix);full_time=time.perf_counter()-t0
        t0=time.perf_counter();matched_x=tfidf.vectorizer.transform(matched);matched_scores=cosine_similarity(matched_x,tfidf.matrix);matched_time=time.perf_counter()-t0
        raw_titles=[x[rep] for p in pids for x in views[p]['selected']];before=cache_total.copy();encode_cached(encoder,raw_titles,cache,cache_total)
        t0=time.perf_counter();profile_vec=np.array([normalized_mean([cache[x[rep]] for x in views[p]['selected']]) for p in pids]);semantic_scores=profile_vec @ candidate_matrix.T;aggregation_time=time.perf_counter()-t0
        # Repeat a bounded real-model subset and check embeddings and ranking order.
        sample_ids=pids[:min(2,len(pids))];sample_texts=sorted({x[rep] for pid in sample_ids for x in views[pid]['selected']})
        repeated=np.asarray(encoder.encode(sample_texts,batch_size=BATCH,normalize_embeddings=True,show_progress_bar=False));dif=float(max(np.max(np.abs(repeated[i]-cache[text])) for i,text in enumerate(sample_texts)))
        if dif>1e-6:raise ValueError('Repeated title embeddings differ beyond tolerance')
        repeat_cache=dict(zip(sample_texts,repeated));repeated_vec=np.array([normalized_mean([repeat_cache[x[rep]] for x in views[pid]['selected']]) for pid in sample_ids]);repeated_scores=repeated_vec @ candidate_matrix.T
        original_scores=semantic_scores[:len(sample_ids)]
        if not np.allclose(original_scores,repeated_scores,atol=1e-6,rtol=0) or not np.array_equal(score_order(original_scores),score_order(repeated_scores)):raise ValueError('Subset ranking reproducibility mismatch')
        matrices={'popularity':np.broadcast_to(pop_vector,(len(pids),len(ids))),'tfidf_full':full_scores,'tfidf_matched':matched_scores,'semantic_titles':semantic_scores}
        for method,matrix in matrices.items():write_rank(folder/(method+'_full.npz'),pids,ids,score_order(matrix),matrix)
        token_rows=[]
        for i,pid in enumerate(pids):
            titles=[x[rep] for x in views[pid]['selected']];token_lengths=[len(encoder.tokenizer(t,add_special_tokens=True,truncation=False)['input_ids']) for t in titles]
            full_tok=len(encoder.tokenizer(full[i],add_special_tokens=True,truncation=False)['input_ids'])
            token_rows.append({'profile_id':pid,'representation':rep,'retained_title_count':len(views[pid]['full'][rep]),'selected_title_count':len(titles),
              'full_characters':len(full[i]),'full_word_tokens':len(re.findall(r'\w+',full[i])),'full_transformer_tokens':full_tok,
              'selected_title_transformer_tokens':sum(token_lengths),'individual_titles_over_256_tokens':sum(x>256 for x in token_lengths),
              'tfidf_full_matching_features':int(full_x[i].nnz),'tfidf_matched_matching_features':int(matched_x[i].nnz)})
        write_csv(folder/'token_coverage.csv',token_rows)
        run_diagnostics[rep]={'profiles':len(pids),'candidate_count':len(ids),'tfidf_full_query_scoring_seconds':full_time,'tfidf_matched_query_scoring_seconds':matched_time,
          'semantic_aggregation_scoring_seconds':aggregation_time,'title_encoding_seconds':cache_total['title_encoding_seconds']-before['title_encoding_seconds'],
          'unique_title_cache_misses':cache_total['unique_cache_misses']-before['unique_cache_misses'],'title_cache_reused_occurrences':cache_total['cache_reused_occurrences']-before['cache_reused_occurrences'],
          'requested_title_occurrences':len(raw_titles),'repeated_profiles':len(sample_ids),'repeat_max_absolute_embedding_difference':dif,
          'full_text_zero_lexical_profiles':sum(r['tfidf_full_matching_features']==0 for r in token_rows),'matched_text_zero_lexical_profiles':sum(r['tfidf_matched_matching_features']==0 for r in token_rows),
          'individual_titles_over_256_tokens':sum(r['individual_titles_over_256_tokens'] for r in token_rows),'total_including_serialization_seconds':time.perf_counter()-t}
        print('Generated rankings',split,rep,len(pids),'unique title cache misses',run_diagnostics[rep]['unique_title_cache_misses'],flush=True)
    # Evaluation references are read only after both representation rankings have been saved.
    refs=read_split_references(b/'source_label_positives.csv',pids)
    for rep in ('masked','original_titles'):
        folder=target/rep;summaries=[];per=[]
        for method in METHODS:
            records=score_rankings(folder/(method+'_full.npz'),refs);summaries.append(metrics_summary(method,records));per.extend([{'method':method,**r} for r in records])
        write_csv(folder/'metrics.csv',summaries);write_csv(folder/'per_profile_metrics.csv',per)
    run={'split':split,'status':'smoke_only' if args.smoke_profiles else 'complete','profiles':len(pids),'candidate_count':len(ids),'input_label_use':'training popularity only; validation/heldout references loaded only after rankings saved',
      'title_view_build_seconds':title_seconds,'model_initialization':model_info,'representations':run_diagnostics,'cache_totals':cache_total,'source_hashes':provenance,'code_hashes':code_hashes()}
    write_json(target/'stage_diagnostics.json',run)
    files={p.relative_to(out).as_posix():sha(p) for p in sorted(target.rglob('*')) if p.is_file()};write_json(target/'stage_manifest.json',{'source_hashes':provenance,'code_hashes':code_hashes(),'output_sha256':files,'status':run['status']})
    print('Completed',split,'stage',target,flush=True)


def freeze(args):
    out=args.output_dir.resolve();root=(ROOT/'outputs').resolve()
    if root not in out.parents:raise ValueError('Output must be under outputs')
    path=out/'protocol/frozen_config.json'
    if path.exists():raise FileExistsError('Frozen configuration exists')
    validation=json.loads((out/'validation/stage_manifest.json').read_text(encoding='utf-8'));config=json.loads((out/'protocol/experimental_config.json').read_text(encoding='utf-8'))
    if validation['status']!='complete' or config['smoke_profiles']:raise ValueError('Cannot freeze a smoke or incomplete validation run')
    source=source_audit(args.benchmark_dir.resolve(),args.rankings_dir.resolve(),args.evaluation_dir.resolve())
    if source!=config['source_hashes'] or validation['source_hashes']!=source or validation['code_hashes']!=code_hashes():raise ValueError('Sources or code changed after validation')
    for name,h in validation['output_sha256'].items():
        if sha(out/name)!=h:raise ValueError('Validation artifact changed')
    locked={'experimental_config_sha256':sha(out/'protocol/experimental_config.json'),'source_hashes':source,'code_hashes':code_hashes(),
      'validation_output_sha256':validation['output_sha256'],'validation_stage_manifest_sha256':sha(out/'validation/stage_manifest.json'),
      'selected_configuration':'single prespecified 12-title hash selection; chosen before validation based on CPU/memory and source title counts, no validation search',
      'heldout_status':'previously examined; exploratory follow-up only'}
    write_json(path,locked);print('Frozen configuration SHA256',sha(path),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['validation','freeze','heldout'],required=True);p.add_argument('--benchmark-dir',type=Path,default=ROOT/'data/benchmarks/oag_interest_v1');p.add_argument('--rankings-dir',type=Path,default=ROOT/'outputs/task015_oag_models_v1');p.add_argument('--evaluation-dir',type=Path,default=ROOT/'outputs/task016_oag_evaluation_v1');p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/task017_improvement_v1');p.add_argument('--smoke-profiles',type=int,default=0)
    a=p.parse_args()
    if a.smoke_profiles<0:p.error('smoke profiles must be nonnegative')
    if a.stage=='freeze':freeze(a)
    else:execute_stage(a,'validation' if a.stage=='validation' else 'heldout')
if __name__=='__main__':main()
